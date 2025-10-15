"""
Training utilities for XML-CNN
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import os
import json
from .metrics import evaluate_model, print_metrics


class Trainer:
    """
    Trainer class for XML-CNN model
    """
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        device,
        learning_rate=0.001,
        weight_decay=0.0,
        save_dir='models'
    ):
        """
        Args:
            model: XML-CNN model
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on
            learning_rate: Learning rate
            weight_decay: Weight decay for regularization
            save_dir: Directory to save model checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = save_dir
        
        # Loss function: Binary Cross Entropy with Logits
        # This combines sigmoid and BCE for numerical stability
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Optimizer: Adam
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=2
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_metrics': []
        }
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
    
    def train_epoch(self):
        """
        Train for one epoch
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc='Training')
        for texts, labels in progress_bar:
            texts = texts.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            logits = self.model(texts)
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def validate(self):
        """
        Validate the model
        
        Returns:
            Average validation loss and metrics
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for texts, labels in tqdm(self.val_loader, desc='Validation'):
                texts = texts.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                logits = self.model(texts)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        # Compute evaluation metrics
        metrics = evaluate_model(self.model, self.val_loader, self.device)
        
        return avg_loss, metrics
    
    def train(self, num_epochs, early_stopping_patience=5):
        """
        Train the model for multiple epochs
        
        Args:
            num_epochs: Number of epochs to train
            early_stopping_patience: Number of epochs to wait before early stopping
        
        Returns:
            Training history
        """
        best_val_metric = 0.0
        patience_counter = 0
        
        print(f"Starting training for {num_epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss, val_metrics = self.validate()
            self.history['val_loss'].append(val_loss)
            self.history['val_metrics'].append(val_metrics)
            print(f"Val Loss: {val_loss:.4f}")
            
            # Print validation metrics
            print_metrics(val_metrics)
            
            # Learning rate scheduling based on P@5
            val_metric = val_metrics.get('P@5', 0.0)
            self.scheduler.step(val_metric)
            
            # Save best model
            if val_metric > best_val_metric:
                best_val_metric = val_metric
                patience_counter = 0
                self.save_checkpoint('best_model.pt', epoch, val_metrics)
                print(f"✓ Saved best model (P@5: {val_metric:.4f})")
            else:
                patience_counter += 1
            
            # Save latest model
            self.save_checkpoint('latest_model.pt', epoch, val_metrics)
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break
        
        print("\nTraining completed!")
        print(f"Best validation P@5: {best_val_metric:.4f}")
        
        return self.history
    
    def save_checkpoint(self, filename, epoch, metrics):
        """
        Save model checkpoint
        
        Args:
            filename: Name of checkpoint file
            epoch: Current epoch
            metrics: Validation metrics
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'history': self.history
        }
        
        checkpoint_path = os.path.join(self.save_dir, filename)
        torch.save(checkpoint, checkpoint_path)
    
    def load_checkpoint(self, filename):
        """
        Load model checkpoint
        
        Args:
            filename: Name of checkpoint file
        
        Returns:
            Checkpoint dictionary
        """
        checkpoint_path = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        
        return checkpoint
    
    def save_history(self, filename='training_history.json'):
        """
        Save training history to JSON file
        
        Args:
            filename: Name of history file
        """
        history_path = os.path.join(self.save_dir, filename)
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        print(f"Training history saved to {history_path}")
