"""
Compact CNN-GRU model for extracting class probabilities from RR sequences
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import logging
from typing import Tuple, List, Dict, Optional, Union
import time

logger = logging.getLogger(__name__)

class RRSequenceDataset(Dataset):
    """
    Dataset class for RR interval sequences
    """
    def __init__(self, sequences: np.ndarray, labels: np.ndarray = None, sequence_length: int = 300):
        """
        Initialize RRSequenceDataset
        
        Args:
            sequences: RR interval sequences
            labels: Corresponding labels (optional)
            sequence_length: Length of each sequence
        """
        self.sequences = sequences
        self.labels = labels
        self.sequence_length = sequence_length
        
        # Pad or truncate sequences to the same length
        self.processed_sequences = []
        for seq in sequences:
            if len(seq) >= self.sequence_length:
                # Truncate if too long
                processed_seq = seq[:self.sequence_length]
            else:
                # Pad with the mean value if too short
                if len(seq) > 0:
                    mean_val = np.mean(seq)
                    processed_seq = np.pad(seq, (0, self.sequence_length - len(seq)), 
                                         mode='constant', constant_values=mean_val)
                else:
                    # If empty sequence, fill with a reasonable default
                    processed_seq = np.full(self.sequence_length, 0.8)  # Default RR interval ~75 BPM
            
            self.processed_sequences.append(processed_seq)
        
        self.processed_sequences = np.array(self.processed_sequences)
    
    def __len__(self):
        return len(self.processed_sequences)
    
    def __getitem__(self, idx):
        sequence = torch.FloatTensor(self.processed_sequences[idx])
        
        if self.labels is not None:
            label = torch.LongTensor([self.labels[idx]])[0]  # Get scalar value
            return sequence, label
        else:
            return sequence

class CNN_GRU_Model(nn.Module):
    """
    Compact CNN-GRU model for RR sequence classification
    """
    def __init__(self, sequence_length: int = 300, n_classes: int = 4, 
                 cnn_channels: List[int] = [16, 32], gru_hidden_size: int = 64):
        """
        Initialize CNN-GRU model
        
        Args:
            sequence_length: Length of input RR sequences
            n_classes: Number of output classes
            cnn_channels: List of CNN channel sizes
            gru_hidden_size: Size of GRU hidden state
        """
        super(CNN_GRU_Model, self).__init__()
        
        self.sequence_length = sequence_length
        self.n_classes = n_classes
        
        # CNN layers for feature extraction
        self.cnn_layers = nn.ModuleList()
        in_channels = 1  # Input is single channel (RR intervals)
        
        for out_channels in cnn_channels:
            self.cnn_layers.append(
                nn.Sequential(
                    nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.MaxPool1d(kernel_size=2, stride=2)
                )
            )
            in_channels = out_channels
            sequence_length //= 2  # Due to max pooling
        
        # Calculate the size after CNN layers
        self.cnn_output_size = in_channels * sequence_length
        
        # GRU layer
        self.gru = nn.GRU(
            input_size=cnn_channels[-1],  # Output from last CNN layer
            hidden_size=gru_hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
            bidirectional=True
        )
        
        # Fully connected layers
        self.fc_layers = nn.Sequential(
            nn.Linear(gru_hidden_size * 2, 128),  # *2 for bidirectional
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, n_classes)
        )
        
        # Softmax for probability output
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self, x):
        # x shape: (batch_size, sequence_length)
        batch_size = x.size(0)
        
        # Reshape for CNN: (batch_size, channels, sequence_length)
        x = x.unsqueeze(1)  # Add channel dimension
        
        # Apply CNN layers
        for cnn_layer in self.cnn_layers:
            x = cnn_layer(x)
        
        # Transpose for GRU: (batch_size, sequence_length, features)
        x = x.transpose(1, 2)  # From (batch, channels, length) to (batch, length, channels)
        
        # Apply GRU
        gru_out, _ = self.gru(x)
        
        # Use the last output
        last_output = gru_out[:, -1, :]  # (batch_size, hidden_size*2)
        
        # Apply fully connected layers
        x = self.fc_layers(last_output)
        
        # Return logits and probabilities
        probabilities = self.softmax(x)
        
        return x, probabilities

class CNN_GRU_Classifier:
    """
    Wrapper class for the CNN-GRU model with training and prediction functionality
    """
    def __init__(self, sequence_length: int = 300, n_classes: int = 4, 
                 learning_rate: float = 0.001, batch_size: int = 32, 
                 epochs: int = 50, device: str = None):
        """
        Initialize CNN-GRU Classifier
        
        Args:
            sequence_length: Length of input RR sequences
            n_classes: Number of output classes
            learning_rate: Learning rate for training
            batch_size: Batch size for training
            epochs: Number of training epochs
            device: Device to use ('cuda' or 'cpu')
        """
        self.sequence_length = sequence_length
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Initialize model
        self.model = CNN_GRU_Model(
            sequence_length=sequence_length,
            n_classes=n_classes
        ).to(self.device)
        
        # Initialize scalers and encoders
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Training history
        self.train_losses = []
        self.val_accuracies = []
        
        logger.info(f"Initialized CNN-GRU model on device: {self.device}")
    
    def prepare_sequences(self, rr_intervals_list: List[np.ndarray]) -> np.ndarray:
        """
        Prepare RR interval sequences for model input
        
        Args:
            rr_intervals_list: List of RR interval arrays
            
        Returns:
            Array of prepared sequences
        """
        sequences = []
        
        for rr_intervals in rr_intervals_list:
            if len(rr_intervals) == 0:
                # If no RR intervals, create a default sequence
                sequence = np.full(self.sequence_length, 0.8)  # Default ~75 BPM
            elif len(rr_intervals) >= self.sequence_length:
                # Truncate if too long
                sequence = rr_intervals[:self.sequence_length]
            else:
                # Pad if too short
                mean_val = np.mean(rr_intervals) if len(rr_intervals) > 0 else 0.8
                sequence = np.pad(
                    rr_intervals, 
                    (0, self.sequence_length - len(rr_intervals)), 
                    mode='constant', 
                    constant_values=mean_val
                )
            
            sequences.append(sequence)
        
        return np.array(sequences)
    
    def train(self, rr_sequences: Union[List[np.ndarray], np.ndarray], 
              labels: np.ndarray, validation_split: float = 0.2, 
              random_state: int = 42) -> Dict[str, List[float]]:
        """
        Train the CNN-GRU model
        
        Args:
            rr_sequences: RR interval sequences
            labels: Corresponding labels
            validation_split: Fraction of data to use for validation
            random_state: Random state for reproducibility
            
        Returns:
            Dictionary with training history
        """
        logger.info("Starting CNN-GRU model training")
        
        # Prepare sequences
        if isinstance(rr_sequences, list):
            X = self.prepare_sequences(rr_sequences)
        else:
            X = rr_sequences
        
        # Encode labels
        y = self.label_encoder.fit_transform(labels)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=random_state, stratify=y
        )
        
        # Create datasets
        train_dataset = RRSequenceDataset(X_train, y_train, self.sequence_length)
        val_dataset = RRSequenceDataset(X_val, y_val, self.sequence_length)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Define loss function and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
        
        # Training loop
        self.model.train()
        train_losses = []
        val_accuracies = []
        
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            # Training phase
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                optimizer.zero_grad()
                logits, _ = self.model(data)
                loss = criterion(logits, target)
                loss.backward()
                
                # Gradient clipping to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_train_loss = epoch_loss / num_batches
            train_losses.append(avg_train_loss)
            
            # Validation phase
            val_accuracy = self._evaluate_model(val_loader)
            val_accuracies.append(val_accuracy)
            
            # Update learning rate based on validation loss
            scheduler.step(avg_train_loss)
            
            if epoch % 10 == 0 or epoch == self.epochs - 1:
                logger.info(f"Epoch {epoch+1}/{self.epochs}, "
                           f"Train Loss: {avg_train_loss:.4f}, "
                           f"Val Accuracy: {val_accuracy:.4f}")
        
        self.train_losses = train_losses
        self.val_accuracies = val_accuracies
        
        logger.info("CNN-GRU model training completed")
        return {
            'train_losses': train_losses,
            'val_accuracies': val_accuracies
        }
    
    def _evaluate_model(self, data_loader) -> float:
        """
        Evaluate model accuracy on a data loader
        
        Args:
            data_loader: DataLoader for evaluation
            
        Returns:
            Accuracy score
        """
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in data_loader:
                data, target = data.to(self.device), target.to(self.device)
                logits, _ = self.model(data)
                _, predicted = torch.max(logits.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        accuracy = correct / total if total > 0 else 0
        self.model.train()  # Switch back to training mode
        return accuracy
    
    def predict_probabilities(self, rr_sequences: Union[List[np.ndarray], np.ndarray]) -> np.ndarray:
        """
        Predict class probabilities for RR sequences
        
        Args:
            rr_sequences: RR interval sequences
            
        Returns:
            Array of class probabilities
        """
        logger.info("Generating CNN-GRU predictions")
        
        # Prepare sequences
        if isinstance(rr_sequences, list):
            X = self.prepare_sequences(rr_sequences)
        else:
            X = rr_sequences
        
        # Create dataset and dataloader
        dataset = RRSequenceDataset(X, sequence_length=self.sequence_length)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        self.model.eval()
        all_probabilities = []
        
        with torch.no_grad():
            for data in dataloader:
                data = data.to(self.device)
                _, probabilities = self.model(data)
                all_probabilities.append(probabilities.cpu().numpy())
        
        # Concatenate all probabilities
        all_probabilities = np.concatenate(all_probabilities, axis=0)
        
        return all_probabilities
    
    def predict_classes(self, rr_sequences: Union[List[np.ndarray], np.ndarray]) -> np.ndarray:
        """
        Predict class labels for RR sequences
        
        Args:
            rr_sequences: RR interval sequences
            
        Returns:
            Array of predicted class labels
        """
        probabilities = self.predict_probabilities(rr_sequences)
        predicted_classes = np.argmax(probabilities, axis=1)
        
        # Decode labels back to original format
        predicted_labels = self.label_encoder.inverse_transform(predicted_classes)
        
        return predicted_labels
    
    def get_model_size(self) -> int:
        """
        Get the number of parameters in the model
        
        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
    
    def get_inference_time(self, rr_sequences: Union[List[np.ndarray], np.ndarray], 
                          num_samples: int = 100) -> float:
        """
        Measure average inference time per sample
        
        Args:
            rr_sequences: RR interval sequences for testing
            num_samples: Number of samples to test
            
        Returns:
            Average inference time per sample in milliseconds
        """
        # Prepare a subset of data for timing
        if isinstance(rr_sequences, list):
            X = self.prepare_sequences(rr_sequences[:num_samples])
        else:
            X = rr_sequences[:num_samples]
        
        # Create dataset and dataloader
        dataset = RRSequenceDataset(X, sequence_length=self.sequence_length)
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)  # Batch size 1 for individual timing
        
        self.model.eval()
        start_time = time.time()
        
        with torch.no_grad():
            for data in dataloader:
                data = data.to(self.device)
                _, _ = self.model(data)
        
        end_time = time.time()
        total_time = (end_time - start_time) * 1000  # Convert to milliseconds
        avg_time_per_sample = total_time / len(dataset)
        
        logger.info(f"Average inference time: {avg_time_per_sample:.2f} ms per sample")
        return avg_time_per_sample