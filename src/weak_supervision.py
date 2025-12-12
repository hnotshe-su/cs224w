# =============================================================================
# src/weak_supervision.py
# Weak Supervision Pipeline for Datacenter Siting
# =============================================================================

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss
)

from src.mlp_teacher_model import MLP, MLPTrainer


class WeakSupervisionPipeline:
    """
    Weak supervision pipeline for pseudo-labeling.
    
    Steps:
        1. Train MLP teacher on original labels
        2. Perform threshold sweep to find optimal pseudo-label threshold
        3. Generate pseudo-labels for high-confidence negatives
        4. Create augmented dataset for student training
    
    Usage:
        pipeline = WeakSupervisionPipeline(data, device='cuda')
        pipeline.train_teacher()
        pipeline.generate_pseudo_labels()
        augmented_data = pipeline.get_augmented_data()
        pipeline.save_results()
        pipeline.summary()
    """
    
    def __init__(
        self,
        data,
        device: str = None,
        results_dir: str = "results",
        # Teacher config
        teacher_hidden: int = 128,
        teacher_dropout: float = 0.5,
        teacher_lr: float = 0.01,
        teacher_epochs: int = 200,
        teacher_patience: int = 20,
        # Pseudo-labeling config
        threshold_range: tuple = (0.70, 0.96, 0.05),
        min_precision: float = 0.75,
        min_pseudo_labels: int = 20,
    ):
        self.data = data
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Teacher config
        self.teacher_hidden = teacher_hidden
        self.teacher_dropout = teacher_dropout
        self.teacher_lr = teacher_lr
        self.teacher_epochs = teacher_epochs
        self.teacher_patience = teacher_patience
        
        # Pseudo-labeling config
        self.threshold_range = np.arange(*threshold_range)
        self.min_precision = min_precision
        self.min_pseudo_labels = min_pseudo_labels
        
        # State (populated during pipeline)
        self.mlp_model = None
        self.teacher_metrics = {}
        self.teacher_train_losses = []
        self.teacher_val_f1s = []
        self.teacher_epochs_trained = 0
        
        self.probs = None
        self.threshold_results = []
        self.optimal_threshold = None
        self.optimal_result = None
        
        self.train_pseudo_positive_indices = None
        self.augmented_data = None
        
        # Label counts
        self.orig_pos = (data.y[data.train_mask] == 1).sum().item()
        self.orig_neg = (data.y[data.train_mask] == 0).sum().item()
        self.aug_pos = None
        self.aug_neg = None
    
    def _compute_metrics(self, y_true, y_pred, y_prob):
        """Compute classification metrics."""
        return {
            "loss": float(log_loss(y_true, y_prob)),
            "auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.0,
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }
    
    def train_teacher(self, verbose: bool = True):
        """
        Step 1: Train MLP teacher model.
        """
        if verbose:
            print("=" * 70)
            print("STEP 1: TRAIN MLP TEACHER MODEL")
            print("=" * 70)
        
        # Compute class weights
        train_labels = self.data.y[self.data.train_mask]
        class_counts = torch.bincount(train_labels)
        class_weights = len(train_labels) / (len(class_counts) * class_counts.float())
        
        if verbose:
            print(f"\nTraining set: {self.orig_pos} pos ({100*self.orig_pos/(self.orig_pos+self.orig_neg):.1f}%) / {self.orig_neg} neg")
            print(f"Class weights: [{class_weights[0]:.4f}, {class_weights[1]:.4f}]")
        
        # Create model
        self.mlp_model = MLP(
            in_channels=self.data.num_node_features,
            hidden_channels=self.teacher_hidden,
            out_channels=2,
            dropout=self.teacher_dropout
        ).to(self.device)
        
        trainer = MLPTrainer(self.mlp_model, device=self.device, class_weights=class_weights)
        optimizer = torch.optim.Adam(self.mlp_model.parameters(), lr=self.teacher_lr, weight_decay=5e-4)
        
        if verbose:
            print(f"\nTraining MLP teacher...")
            print("-" * 50)
        
        best_val_f1 = 0
        patience_counter = 0
        best_state = None
        
        for epoch in range(1, self.teacher_epochs + 1):
            loss = trainer.train_epoch(self.data, optimizer, train_mask=self.data.train_mask)
            val_metrics = trainer.evaluate(self.data, mask=self.data.val_mask, return_metrics=True)
            val_f1 = val_metrics['f1']
            
            self.teacher_train_losses.append(loss)
            self.teacher_val_f1s.append(val_f1)
            
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                patience_counter = 0
                best_state = self.mlp_model.state_dict().copy()
            else:
                patience_counter += 1
            
            if patience_counter >= self.teacher_patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch}")
                break
            
            if verbose and epoch % 20 == 0:
                print(f"Epoch {epoch:3d}/{self.teacher_epochs} | Loss: {loss:.4f} | Val F1: {val_f1:.4f}")
        
        self.mlp_model.load_state_dict(best_state)
        self.teacher_epochs_trained = len(self.teacher_train_losses)
        
        # Evaluate and store probabilities
        self._evaluate_teacher(verbose)
        
        if verbose:
            print(f"\n✓ MLP teacher trained ({self.teacher_epochs_trained} epochs, best Val F1: {best_val_f1:.4f})")
        
        return self
    
    def _evaluate_teacher(self, verbose: bool = True):
        """Evaluate teacher and store probabilities."""
        self.mlp_model.eval()
        with torch.no_grad():
            logits = self.mlp_model(self.data.x.to(self.device))
            self.probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
        
        # Compute metrics for each split
        for split_name, mask in [("train", self.data.train_mask), 
                                  ("val", self.data.val_mask), 
                                  ("test", self.data.test_mask)]:
            mask_np = mask.cpu().numpy()
            y_true = self.data.y[mask].cpu().numpy()
            y_pred = preds[mask_np]
            y_prob = self.probs[mask_np]
            self.teacher_metrics[split_name] = self._compute_metrics(y_true, y_pred, y_prob)
        
        if verbose:
            print(f"\nMLP Teacher Performance:")
            for split in ["train", "val", "test"]:
                m = self.teacher_metrics[split]
                print(f"  {split.capitalize():5s} | AUC: {m['auc']:.4f} | F1: {m['f1']:.4f} | Prec: {m['precision']:.4f} | Recall: {m['recall']:.4f}")
    
    def generate_pseudo_labels(self, verbose: bool = True):
        """
        Step 2 & 3: Threshold sweep and pseudo-label generation.
        """
        if self.probs is None:
            raise RuntimeError("Must call train_teacher() first")
        
        if verbose:
            print("\n" + "=" * 70)
            print("STEP 2: THRESHOLD SWEEP & PSEUDO-LABEL GENERATION")
            print("=" * 70)
        
        # Get training negatives
        train_negative_mask = self.data.train_mask & (self.data.y == 0)
        train_negative_indices = torch.where(train_negative_mask)[0]
        train_negative_probs = self.probs[train_negative_mask.cpu().numpy()]
        
        if verbose:
            print(f"\nTraining negatives: {len(train_negative_indices)}")
            print(f"  Max confidence: {train_negative_probs.max():.4f}")
        
        # Threshold sweep
        val_probs = self.probs[self.data.val_mask.cpu().numpy()]
        val_true = self.data.y[self.data.val_mask].cpu().numpy()
        
        if verbose:
            print(f"\nThreshold Sweep:")
            print("-" * 70)
            print(f"{'Threshold':<12} {'Pseudo-Pos':<12} {'Precision':<12} {'Recall':<12} {'F1':<12}")
            print("-" * 70)
        
        for threshold in self.threshold_range:
            val_preds = (val_probs >= threshold).astype(int)
            precision = precision_score(val_true, val_preds, zero_division=0)
            recall = recall_score(val_true, val_preds, zero_division=0)
            f1 = f1_score(val_true, val_preds, zero_division=0)
            pseudo_count = (train_negative_probs >= threshold).sum()
            
            self.threshold_results.append({
                'threshold': float(threshold),
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1),
                'train_pseudo_pos_count': int(pseudo_count),
            })
            
            if verbose:
                print(f"{threshold:<12.2f} {pseudo_count:<12} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f}")
        
        # Select optimal threshold
        valid = [r for r in self.threshold_results if r['precision'] >= self.min_precision]
        
        if valid:
            valid_enough = [r for r in valid if r['train_pseudo_pos_count'] >= self.min_pseudo_labels]
            if valid_enough:
                valid_enough.sort(key=lambda x: -x['precision'])
                self.optimal_result = valid_enough[0]
            else:
                valid.sort(key=lambda x: -x['precision'])
                self.optimal_result = valid[0]
            self.optimal_threshold = self.optimal_result['threshold']
            if verbose:
                print(f"\n✓ Selected threshold: {self.optimal_threshold:.2f} (precision >= {self.min_precision})")
        else:
            for r in self.threshold_results:
                r['balanced_score'] = r['precision'] * np.sqrt(r['train_pseudo_pos_count'])
            self.threshold_results.sort(key=lambda x: -x['balanced_score'])
            self.optimal_result = self.threshold_results[0]
            self.optimal_threshold = self.optimal_result['threshold']
            if verbose:
                print(f"\n⚠ No threshold met precision >= {self.min_precision}")
                print(f"  Using balanced selection: {self.optimal_threshold:.2f}")
        
        # Generate pseudo-labels
        pseudo_mask = train_negative_probs >= self.optimal_threshold
        self.train_pseudo_positive_indices = train_negative_indices[pseudo_mask]
        
        augmented_y = self.data.y.clone()
        augmented_y[self.train_pseudo_positive_indices] = 1
        
        self.aug_pos = (augmented_y[self.data.train_mask] == 1).sum().item()
        self.aug_neg = (augmented_y[self.data.train_mask] == 0).sum().item()
        
        # Create augmented data
        self.augmented_data = self.data.clone()
        self.augmented_data.y = augmented_y
        self.augmented_data.pseudo_positive_mask = torch.zeros(self.data.num_nodes, dtype=torch.bool)
        self.augmented_data.pseudo_positive_mask[self.train_pseudo_positive_indices] = True
        
        if verbose:
            print(f"  Precision:        {self.optimal_result['precision']:.4f}")
            print(f"  Pseudo-positives: {len(self.train_pseudo_positive_indices)}")
            print(f"\nLabel distribution:")
            print(f"  Original:  {self.orig_pos} pos / {self.orig_neg} neg")
            print(f"  Augmented: {self.aug_pos} pos / {self.aug_neg} neg")
            print(f"\n✓ Augmented data created")
        
        return self
    
    def get_augmented_data(self):
        """Return the augmented data object."""
        if self.augmented_data is None:
            raise RuntimeError("Must call generate_pseudo_labels() first")
        return self.augmented_data
    
    def save_results(self, verbose: bool = True):
        """Save teacher results and augmented data."""
        # Teacher results JSON
        results = {
            "model_config": {
                "type": "MLP",
                "hidden_channels": self.teacher_hidden,
                "dropout": self.teacher_dropout,
            },
            "training_config": {
                "learning_rate": self.teacher_lr,
                "epochs_trained": self.teacher_epochs_trained,
                "patience": self.teacher_patience,
            },
            "train_metrics": self.teacher_metrics.get("train", {}),
            "val_metrics": self.teacher_metrics.get("val", {}),
            "test_metrics": self.teacher_metrics.get("test", {}),
            "pseudo_labeling": {
                "threshold": self.optimal_threshold,
                "num_pseudo_positives": len(self.train_pseudo_positive_indices),
                "num_training_negatives": self.orig_neg,
                "conversion_rate": len(self.train_pseudo_positive_indices) / self.orig_neg,
                "original_positive_count": self.orig_pos,
                "augmented_positive_count": self.aug_pos,
            },
            "training_history": {
                "train_loss": self.teacher_train_losses,
                "val_f1": self.teacher_val_f1s,
            },
        }
        
        results_path = self.results_dir / "mlp_teacher_results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2)
        
        # Augmented data
        data_path = Path("datasets/data/model/homogeneous/county_graph_augmented.pt")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.augmented_data, data_path)
        
        if verbose:
            print(f"\n✓ Results saved to {results_path}")
            print(f"✓ Augmented data saved to {data_path}")
        
        return self
    
    def plot(self, save: bool = True):
        """Visualize the pipeline results."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Plot 1: Training curve
        ax1 = axes[0]
        ax1.plot(self.teacher_train_losses, label='Train Loss', color='steelblue', linewidth=2)
        ax1_twin = ax1.twinx()
        ax1_twin.plot(self.teacher_val_f1s, label='Val F1', color='coral', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss', color='steelblue')
        ax1_twin.set_ylabel('Val F1', color='coral')
        ax1.set_title('MLP Teacher Training')
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')
        ax1.grid(alpha=0.3)
        
        # Plot 2: Confidence distribution
        train_neg_mask = self.data.train_mask & (self.data.y == 0)
        train_neg_probs = self.probs[train_neg_mask.cpu().numpy()]
        
        ax2 = axes[1]
        ax2.hist(train_neg_probs, bins=50, color='steelblue', edgecolor='white', alpha=0.7)
        ax2.axvline(x=self.optimal_threshold, color='red', linestyle='--', linewidth=2, 
                    label=f'Threshold: {self.optimal_threshold:.2f}')
        ax2.set_xlabel('Confidence (Class 1)')
        ax2.set_ylabel('Count')
        ax2.set_title('Confidence Distribution\n(Training Negatives)')
        ax2.legend()
        ax2.grid(alpha=0.3)
        
        # Plot 3: Threshold sweep
        ax3 = axes[2]
        thresholds = [r['threshold'] for r in self.threshold_results]
        precisions = [r['precision'] for r in self.threshold_results]
        pseudo_counts = [r['train_pseudo_pos_count'] for r in self.threshold_results]
        
        ax3.plot(thresholds, precisions, marker='o', label='Precision', color='steelblue', linewidth=2)
        ax3_twin = ax3.twinx()
        ax3_twin.bar(thresholds, pseudo_counts, width=0.03, alpha=0.3, color='coral')
        ax3.axvline(x=self.optimal_threshold, color='green', linestyle='--', linewidth=2)
        ax3.set_xlabel('Threshold')
        ax3.set_ylabel('Precision', color='steelblue')
        ax3_twin.set_ylabel('Pseudo-positive Count', color='coral')
        ax3.set_title('Threshold Selection')
        ax3.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            save_path = self.results_dir / "weak_supervision_teacher.png"
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
        return self
    
    def summary(self):
        """Print pipeline summary."""
        n_pseudo = len(self.train_pseudo_positive_indices) if self.train_pseudo_positive_indices is not None else 0
        conversion = 100 * n_pseudo / self.orig_neg if self.orig_neg > 0 else 0
        
        print("\n" + "=" * 70)
        print("WEAK SUPERVISION PIPELINE SUMMARY")
        print("=" * 70)
        print(f"""
  MLP Teacher:
    • Epochs trained:     {self.teacher_epochs_trained}
    • Test AUC:           {self.teacher_metrics.get('test', {}).get('auc', 0):.4f}
    • Test F1:            {self.teacher_metrics.get('test', {}).get('f1', 0):.4f}

  Pseudo-Labeling:
    • Threshold:          {self.optimal_threshold:.2f}
    • Pseudo-positives:   {n_pseudo} ({conversion:.1f}% of negatives)
    • Original positives: {self.orig_pos}
    • Augmented positives:{self.aug_pos}

  Next: Train GCN student on pipeline.get_augmented_data()
""")
        print("=" * 70)
        return self