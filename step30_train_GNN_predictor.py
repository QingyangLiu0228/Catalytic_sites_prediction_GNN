import os, sys, torch, random
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Dataset, Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import NNConv, global_mean_pool
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.optim.lr_scheduler import ReduceLROnPlateau


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    def __init__(self, patience=15, min_delta=1e-4, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None

    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = val_score
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        return False


class WarmupScheduler:
    """Learning rate warmup for the first few epochs."""
    def __init__(self, optimizer, warmup_epochs=5, base_lr=None):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_lrs = [group['lr'] for group in optimizer.param_groups] if base_lr is None else base_lr
        self.current_epoch = 0

    def step(self):
        if self.current_epoch < self.warmup_epochs:
            warmup_factor = (self.current_epoch + 1) / self.warmup_epochs
            for i, group in enumerate(self.optimizer.param_groups):
                group['lr'] = self.base_lrs[i] * warmup_factor
        self.current_epoch += 1


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


class ProgressiveFeatureScheduler:
    """Scheduler to gradually introduce additional features during training."""
    def __init__(self, total_epochs, gnn_only_epochs=20, full_feature_epoch=40):
        self.total_epochs = total_epochs
        self.gnn_only_epochs = gnn_only_epochs
        self.full_feature_epoch = full_feature_epoch

    def get_feature_weights(self, epoch):
        """Returns weights for (feature1, feature2) based on current epoch."""
        if epoch < self.gnn_only_epochs:
            return 0.0, 0.0  # Only GNN
        elif epoch < self.full_feature_epoch:
            # Gradually introduce features with different rates
            progress = (epoch - self.gnn_only_epochs) / (self.full_feature_epoch - self.gnn_only_epochs)
            # Feature1 (1280-dim) introduced more slowly due to its richness
            feat1_weight = progress * 0.6  # Max weight 0.6
            # Feature2 (6-dim) introduced slightly faster
            feat2_weight = progress * 0.8  # Max weight 0.8
            return feat1_weight, feat2_weight
        else:
            return 1.0, 1.0  # Full features


class StochasticFeatureRegularization(nn.Module):
    """Applies stochastic regularization to prevent overfitting on simple features."""
    def __init__(self, dropout_prob=0.3, noise_std=0.1):
        super().__init__()
        self.dropout_prob = dropout_prob
        self.noise_std = noise_std

    def forward(self, features, training=True):
        if not training:
            return features

        # Feature dropout - randomly zero out entire feature vectors
        if torch.rand(1).item() < self.dropout_prob:
            return torch.zeros_like(features)

        # Add noise to prevent overfitting
        if self.noise_std > 0:
            noise = torch.randn_like(features) * self.noise_std
            return features + noise

        return features


class ResidueGNN(nn.Module):
    def __init__(self, node_feature_dim, edge_feature_dim, hidden_channels=64, num_classes=4,
                 dropout_rate=0.3, num_layers=4, use_attention=True,
                 additional_feature_dim1=0, additional_feature_dim2=0):
        super(ResidueGNN, self).__init__()
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.use_attention = use_attention

        # Input normalization
        self.input_norm = nn.LayerNorm(node_feature_dim)
        self.edge_norm = nn.LayerNorm(edge_feature_dim)

        # Convolutional layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.residuals = nn.ModuleList()

        # First layer: node_feature_dim -> hidden_channels
        edge_net_1 = nn.Sequential(
            nn.Linear(edge_feature_dim, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_channels // 2, node_feature_dim * hidden_channels)
        )
        self.convs.append(NNConv(node_feature_dim, hidden_channels, nn=edge_net_1))
        self.bns.append(nn.BatchNorm1d(hidden_channels))
        self.residuals.append(nn.Linear(node_feature_dim, hidden_channels))

        # Subsequent layers: hidden_channels -> hidden_channels
        for i in range(1, num_layers):
            edge_net_i = nn.Sequential(
                nn.Linear(edge_feature_dim, hidden_channels // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_channels // 2, hidden_channels * hidden_channels)
            )
            self.convs.append(NNConv(hidden_channels, hidden_channels, nn=edge_net_i))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
            self.residuals.append(nn.Identity())  # No projection needed

        # Attention mechanism (optional)
        if use_attention:
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_channels,
                num_heads=8,
                dropout=dropout_rate,
                batch_first=True
            )
            self.attention_norm = nn.LayerNorm(hidden_channels)

        # Adaptive target dimensions based on input complexity
        gnn_target_dim = hidden_channels      # 64 - keep GNN embedding as-is
        feat1_target_dim = 32                 # 1280 → 32 (heavy compression)
        feat2_target_dim = 16                 # 6 → 16 (modest expansion)

        # Feature projection networks with different target dimensions
        if additional_feature_dim1 > 0:
            self.feature1_projector = nn.Sequential(
                nn.Linear(additional_feature_dim1, 256),    # 1280 → 256
                nn.LayerNorm(256),  # Changed from BatchNorm1d for better stability with variable batch sizes
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 64),                         # 256 → 64
                nn.ReLU(),
                nn.Dropout(dropout_rate * 0.5),
                nn.Linear(64, feat1_target_dim)             # 64 → 32
            )

        if additional_feature_dim2 > 0:
            self.feature2_projector = nn.Sequential(
                nn.Linear(additional_feature_dim2, feat2_target_dim),  # 6 → 16 (direct projection)
                nn.ReLU(),
                nn.Dropout(dropout_rate * 0.3)  # Light dropout for small feature
            )

        # Stochastic regularization for additional features
        self.feature1_regularizer = StochasticFeatureRegularization(dropout_prob=0.4, noise_std=0.2)
        self.feature2_regularizer = StochasticFeatureRegularization(dropout_prob=0.3, noise_std=0.1)

        # Calculate total classifier input dimension
        classifier_input_dim = gnn_target_dim  # 64
        if additional_feature_dim1 > 0:
            classifier_input_dim += feat1_target_dim  # +32 = 96
        if additional_feature_dim2 > 0:
            classifier_input_dim += feat2_target_dim  # +16 = 112

        print(f"Classifier input dimension: {classifier_input_dim}")

        # Enhanced classifier with intermediate layers
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, hidden_channels),        # 112 → 64
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_channels, hidden_channels // 2),        # 64 → 32
            nn.ReLU(),
            nn.Dropout(dropout_rate // 2),
            nn.Linear(hidden_channels // 2, num_classes)             # 32 → 4
        )

        self.dropout = dropout_rate

    def forward(self, data, feature_weights=(1.0, 1.0)):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # Input normalization
        x = self.input_norm(x)
        edge_attr = self.edge_norm(edge_attr)

        # GNN layers
        for i in range(self.num_layers):
            # Residual connection preparation
            if i == 0:
                x_res = self.residuals[i](x)
            else:
                x_res = x

            # Convolution
            x = self.convs[i](x, edge_index, edge_attr)
            x = self.bns[i](x)
            x = F.relu(x + x_res)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Extract central node embeddings
        central_node_embedding = x[data.ptr[:-1]]

        # Optional self-attention on central nodes
        if self.use_attention and central_node_embedding.size(0) > 1:
            # Reshape for attention: (batch_size, 1, hidden_dim)
            attn_input = central_node_embedding.unsqueeze(1)
            attn_output, _ = self.attention(attn_input, attn_input, attn_input)
            central_node_embedding = self.attention_norm(
                central_node_embedding + attn_output.squeeze(1)
            )

        # Project additional features to their target dimensions with progressive weighting and regularization
        features_to_concat = [central_node_embedding]  # Shape: (batch, 64)

        if hasattr(data, 'additional_features1') and data.additional_features1 is not None:
            projected_feat1 = self.feature1_projector(data.additional_features1)  # (batch, 32)
            # Apply stochastic regularization
            projected_feat1 = self.feature1_regularizer(projected_feat1, self.training)
            # Apply progressive weighting
            projected_feat1 = projected_feat1 * feature_weights[0]
            features_to_concat.append(projected_feat1)

        if hasattr(data, 'additional_features2') and data.additional_features2 is not None:
            projected_feat2 = self.feature2_projector(data.additional_features2)  # (batch, 16)
            # Apply stochastic regularization
            projected_feat2 = self.feature2_regularizer(projected_feat2, self.training)
            # Apply progressive weighting
            projected_feat2 = projected_feat2 * feature_weights[1]
            features_to_concat.append(projected_feat2)

        # Concatenate all features: [64 + weighted_32 + weighted_16] dimensions
        combined_features = torch.cat(features_to_concat, dim=1)

        # Classification
        out = self.classifier(combined_features)
        return out, central_node_embedding


def train_epoch(model, dataloader, criterion, optimizer, device, use_mixed_precision=True, feature_weights=(1.0, 1.0)):
    model.train()
    total_loss = 0

    # Mixed precision training
    if use_mixed_precision and torch.cuda.is_available():
        from torch.cuda.amp import autocast, GradScaler
        scaler = GradScaler()

        for data in dataloader:
            data = data.to(device, non_blocking=True)
            optimizer.zero_grad()

            with autocast():
                outputs, _ = model(data, feature_weights)
                loss = criterion(outputs, data.y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * data.num_graphs
    else:
        # Standard training (fallback for CPU)
        for data in dataloader:
            data = data.to(device)
            optimizer.zero_grad()
            outputs, _ = model(data, feature_weights)
            loss = criterion(outputs, data.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item() * data.num_graphs

    return total_loss / len(dataloader.dataset)


def test_model(model, dataloader, criterion, device, epoch=0, mode='val', feature_weights=(1.0, 1.0)):
    model.eval()
    total_loss = 0
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            outputs, _ = model(data, feature_weights)
            loss = criterion(outputs, data.y)
            total_loss += loss.item() * data.num_graphs

            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_labels.extend(data.y.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

    avg_loss = total_loss / len(dataloader.dataset)
    accuracy = accuracy_score(all_labels, all_preds)

    # AUC1: Binary classification - Class 3 vs All Others (0,1,2)
    all_labels_np = np.array(all_labels)
    all_probs_np = np.array(all_probs)
    binary_labels_class3 = (all_labels_np == 3).astype(int)  # Class 3 = 1, Others = 0
    probs_for_class3 = all_probs_np[:, 3]  # Probability of class 3
    auc1 = roc_auc_score(binary_labels_class3, probs_for_class3)

    # AUC2: Binary classification - Class 0 vs Class 3 only (existing metric)
    hard_class_A = 0
    hard_class_B = 3
    mask = (all_labels_np == hard_class_A) | (all_labels_np == hard_class_B)
    filtered_labels = all_labels_np[mask]
    filtered_probs = all_probs_np[mask]
    binary_labels = (filtered_labels == hard_class_B).astype(int)
    probs_for_class_B = filtered_probs[:, hard_class_B]
    auc2 = roc_auc_score(binary_labels, probs_for_class_B)

    return avg_loss, accuracy, auc1, auc2


if __name__ == '__main__':
    EMBEDDING_DIM = 31
    EDGE_FEATURE_DIM = 5
    NUM_CLASSES = 4
    NUM_EPOCHS = 160
    upweight = 3
    BATCH_SIZE = 32
    LEARNING_RATE = 0.0004
    RANDOM_SEED = int(sys.argv[3])

    # Set all random seeds for reproducibility
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_SEED)

    # Additional settings for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Using random seed: {RANDOM_SEED}")

    out_dir = 'step30' + sys.argv[1] + '/' + sys.argv[2] + '/seed' + sys.argv[3]
    os.system('mkdir ' + out_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResidueGNN(
        node_feature_dim=EMBEDDING_DIM,
        edge_feature_dim=EDGE_FEATURE_DIM,
        hidden_channels=64,  # Increased from default 64
        num_classes=NUM_CLASSES,
        dropout_rate=0.4,     # Decreased from 0.35
        num_layers=3,         # Configurable depth
        use_attention=True,   # Enable attention mechanism
        additional_feature_dim1=1280,  # Large feature dimension
        additional_feature_dim2=6      # Small feature dimension
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('Total number of parameters: ' + str(total_params), flush=True)
    class_weights = torch.tensor([1.0, 1.0, 1.0, upweight], device=device)

    print("AUC Metrics: AUC1 = Class 3 vs All Others (0,1,2), AUC2 = Class 0 vs Class 3 only")
    # Reduce gamma since we now have proper class weighting
    criterion = FocalLoss(weight=class_weights, gamma=1.5)

    # Enhanced optimizer with branch-specific learning rates to balance multi-modal learning
    optimizer = optim.AdamW([
        # GNN components - higher LR to encourage meaningful graph representations
        {'params': [p for name, p in model.named_parameters()
                    if any(x in name for x in ['convs', 'bns', 'residuals', 'attention'])],
         'lr': LEARNING_RATE * 1.2, 'weight_decay': 1e-5},

        # Feature1 projector (1280-dim) - much lower LR to slow down learning
        {'params': [p for name, p in model.named_parameters()
                    if 'feature1_projector' in name],
         'lr': LEARNING_RATE * 0.05, 'weight_decay': 1e-2},  # Heavy regularization

        # Feature2 projector (6-dim) - low LR to prevent dominance
        {'params': [p for name, p in model.named_parameters()
                    if 'feature2_projector' in name],
         'lr': LEARNING_RATE * 0.1, 'weight_decay': 5e-3},

        # Classifier - moderate LR
        {'params': [p for name, p in model.named_parameters() if 'classifier' in name],
         'lr': LEARNING_RATE * 0.8, 'weight_decay': 1e-3},

        # Other parameters (input norms, etc.) - standard LR
        {'params': [p for name, p in model.named_parameters()
                    if not any(x in name for x in ['convs', 'bns', 'residuals', 'attention',
                                                   'feature1_projector', 'feature2_projector', 'classifier'])],
         'lr': LEARNING_RATE, 'weight_decay': 1e-4}
    ])

    # Cosine annealing scheduler with warmup
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    main_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=LEARNING_RATE * 0.01)
    warmup_scheduler = WarmupScheduler(optimizer, warmup_epochs=5)

    # Progressive feature scheduler for balanced multi-modal learning
    feature_scheduler = ProgressiveFeatureScheduler(
        total_epochs=NUM_EPOCHS,
        gnn_only_epochs=20,      # First 20 epochs: GNN learning only
        full_feature_epoch=40    # Epoch 40: full feature integration
    )

    print(f"Multi-modal training schedule:")
    print(f"- Epochs 1-20: GNN learning only (feature weights: 0.0, 0.0)")
    print(f"- Epochs 21-40: Progressive feature introduction")
    print(f"- Epochs 41+: Full feature integration (feature weights: 1.0, 1.0)")


    fp = open('step28' + sys.argv[1] + '/' + sys.argv[2] + '_result','r')
    cys2label = {}
    for line in fp:
        words = line.split()
        prot = words[1]
        try:
            cys2label[prot]
        except KeyError:
            cys2label[prot] = {}
        cys2label[prot][words[2]] = int(words[3])
    fp.close()

    cys2N = {}
    cys2E = {}
    cys2F = {}
    cys2M = {}  # Additional features 1 (1280-dim)
    cys2P = {}  # Additional features 2 (6-dim)
    for prot in cys2label.keys():
        cys2N[prot] = {}
        cys2E[prot] = {}
        cys2F[prot] = {}
        cys2M[prot] = {}
        cys2P[prot] = {}

        npz = np.load('step29' + sys.argv[1] + '/' + prot + '.npz')
        for cys in cys2label[prot].keys():
            cys2N[prot][cys] = np.copy(npz[cys + '_N']).astype(np.float32)
            cys2E[prot][cys] = np.copy(npz[cys + '_E']).astype(np.int64)
            cys2F[prot][cys] = np.copy(npz[cys + '_F']).astype(np.float32)
            cys2M[prot][cys] = np.copy(npz[cys + '_M']).astype(np.float32)  # Shape: (1280,)
            cys2P[prot][cys] = np.copy(npz[cys + '_P']).astype(np.float32)  # Shape: (6,)

    best_val_auc2 = -1.0
    best_epoch = -1
    # Increased patience and reduced min_delta for progressive training with epoch 20+ cutoff
    early_stopping = EarlyStopping(patience=25, min_delta=5e-5)

    for epoch in range(NUM_EPOCHS):
        fp = open('step28' + sys.argv[1] + '/' + sys.argv[2] + '/train_' + str(epoch) + '.list','r')
        train_prots = []
        for line in fp:
            words = line.split()
            train_prots.append(words[0])
        fp.close()

        train_dataset = []
        for prot in train_prots:
            for cys in cys2label[prot].keys():
                node_features = torch.from_numpy(cys2N[prot][cys])
                edge_index = torch.from_numpy(cys2E[prot][cys])
                edge_attr = torch.from_numpy(cys2F[prot][cys])
                label = torch.tensor(cys2label[prot][cys], dtype=torch.long)

                # Load additional features
                additional_feat1 = torch.from_numpy(cys2M[prot][cys]).unsqueeze(0)  # Shape: (1, 1280)
                additional_feat2 = torch.from_numpy(cys2P[prot][cys]).unsqueeze(0)  # Shape: (1, 6)

                train_graph = Data(
                    x=node_features,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=label,
                    additional_features1=additional_feat1,
                    additional_features2=additional_feat2
                )
                train_dataset.append(train_graph)


        fp = open('step28' + sys.argv[1] + '/' + sys.argv[2] + '/val_' + str(epoch) + '.list','r')
        val_prots = []
        for line in fp:
            words = line.split()
            val_prots.append(words[0])
        fp.close()

        val_dataset = []
        for prot in val_prots:
            for cys in cys2label[prot].keys():
                node_features = torch.from_numpy(cys2N[prot][cys])
                edge_index = torch.from_numpy(cys2E[prot][cys])
                edge_attr = torch.from_numpy(cys2F[prot][cys])
                label = torch.tensor(cys2label[prot][cys], dtype=torch.long)

                # Load additional features
                additional_feat1 = torch.from_numpy(cys2M[prot][cys]).unsqueeze(0)  # Shape: (1, 1280)
                additional_feat2 = torch.from_numpy(cys2P[prot][cys]).unsqueeze(0)  # Shape: (1, 6)

                val_graph = Data(
                    x=node_features,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=label,
                    additional_features1=additional_feat1,
                    additional_features2=additional_feat2
                )
                val_dataset.append(val_graph)


        fp = open('step28' + sys.argv[1] + '/' + sys.argv[2] + '/test_' + str(epoch) + '.list','r')
        test_prots = []
        for line in fp:
            words = line.split()
            test_prots.append(words[0])
        fp.close()

        test_dataset = []
        for prot in test_prots:
            for cys in cys2label[prot].keys():
                node_features = torch.from_numpy(cys2N[prot][cys])
                edge_index = torch.from_numpy(cys2E[prot][cys])
                edge_attr = torch.from_numpy(cys2F[prot][cys])
                label = torch.tensor(cys2label[prot][cys], dtype=torch.long)

                # Load additional features
                additional_feat1 = torch.from_numpy(cys2M[prot][cys]).unsqueeze(0)  # Shape: (1, 1280)
                additional_feat2 = torch.from_numpy(cys2P[prot][cys]).unsqueeze(0)  # Shape: (1, 6)

                test_graph = Data(
                    x=node_features,
                    edge_index=edge_index,
                    edge_attr=edge_attr,
                    y=label,
                    additional_features1=additional_feat1,
                    additional_features2=additional_feat2
                )
                test_dataset.append(test_graph)

        # Enhanced DataLoaders with performance optimizations
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                 num_workers=2, pin_memory=torch.cuda.is_available(),
                                 persistent_workers=True if torch.cuda.is_available() else False,
                                 drop_last=True)  # Drop last incomplete batch to avoid BatchNorm issues
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                               num_workers=2, pin_memory=torch.cuda.is_available(),
                               drop_last=False)  # Keep all validation samples
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=2, pin_memory=torch.cuda.is_available(),
                                drop_last=False)  # Keep all test samples
        # Get progressive feature weights for current epoch
        feature_weights = feature_scheduler.get_feature_weights(epoch)

        # Training with progressive features
        loss = train_epoch(model, train_loader, criterion, optimizer, device,
                          use_mixed_precision=True, feature_weights=feature_weights)

        # Validation and testing with current feature weights (gradually increasing)
        Vlos, Vacc, Vauc1, Vauc2 = test_model(model, val_loader, criterion, device,
                                              epoch+1, mode='val', feature_weights=feature_weights)
        Tlos, Tacc, Tauc1, Tauc2 = test_model(model, test_loader, criterion, device,
                                              epoch+1, mode='test', feature_weights=feature_weights)

        # Learning rate scheduling with warmup
        if epoch < 5:
            warmup_scheduler.step()
        else:
            main_scheduler.step()
        lrate = optimizer.param_groups[0]['lr']

        # Save only the best model by val AUC2 after epoch 20 (hard cutoff)
        # This ensures we only save models that have been trained with progressive features
        if epoch >= 19 and Vauc2 > best_val_auc2:  # epoch >= 19 means epoch 20+
            best_val_auc2 = Vauc2
            best_epoch = epoch + 1
            best_path = os.path.join(out_dir, 'model_best.pth')
            torch.save(model.state_dict(), best_path)
            print(f'New best model saved at epoch {epoch+1} with Val AUC2: {Vauc2:.4f}', flush=True)

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            ckpt_path = os.path.join(out_dir, f'model_epoch{epoch+1}.pth')
            torch.save(model.state_dict(), ckpt_path)

        # Print training metrics
        # Vauc1 = Class 3 vs All Others (0,1,2) binary AUC
        # Vauc2 = Class 0 vs Class 3 only binary AUC
        feat_w1, feat_w2 = feature_weights
        print(f'Epoch {epoch+1:02} | Rate: {lrate:.6f} | Loss: {loss:.4f} | FeatW: {feat_w1:.2f},{feat_w2:.2f} | Val: {Vlos:.4f} {Vacc:.3f} {Vauc1:.3f} {Vauc2:.3f} | Test: {Tlos:.4f} {Tacc:.3f} {Tauc1:.3f} {Tauc2:.3f} | BestEpoch: {best_epoch}', flush=True)

        # Early stopping check (only start after epoch 20)
        # This allows the progressive feature scheduling to complete its initial phase
        if epoch >= 19 and early_stopping(Vauc2, model):
            print(f'Early stopping at epoch {epoch+1}. Best validation AUC2: {best_val_auc2:.4f}', flush=True)
            break