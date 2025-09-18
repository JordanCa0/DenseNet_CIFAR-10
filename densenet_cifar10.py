import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import random
import time

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

class DenseNetFeatureExtractor:
    """
    A class to extract features from images using pre-trained DenseNet
    """
    def __init__(self, model_name='densenet121', pretrained=True):
        """
        Initialize the DenseNet feature extractor
        
        Args:
            model_name: Which DenseNet variant to use
            pretrained: Whether to use pre-trained weights
        """
        print("⏱️  Initializing DenseNet feature extractor...")
        start_time = time.time()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load pre-trained DenseNet
        model_load_start = time.time()
        if model_name == 'densenet121':
            self.model = torchvision.models.densenet121(pretrained=pretrained)
        elif model_name == 'densenet161':
            self.model = torchvision.models.densenet161(pretrained=pretrained)
        else:
            raise ValueError("Supported models: densenet121, densenet161")
        
        model_load_time = time.time() - model_load_start
        print(f"   Model loading took: {model_load_time:.2f} seconds")
        
        # Remove the final classification layer to get features
        # DenseNet structure: features -> classifier
        self.feature_extractor = self.model.features
        
        # Add global average pooling to get fixed-size features
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Move model to device and set to evaluation mode
        device_move_start = time.time()
        self.feature_extractor = self.feature_extractor.to(self.device)
        self.global_pool = self.global_pool.to(self.device)
        self.feature_extractor.eval()
        device_move_time = time.time() - device_move_start
        print(f"   Moving to device took: {device_move_time:.2f} seconds")
        
        feature_dim = self._get_feature_dim()
        
        total_time = time.time() - start_time
        print(f"Feature extractor loaded: {model_name}")
        print(f"Feature dimension: {feature_dim}")
        print(f"✅ Initialization completed in: {total_time:.2f} seconds\n")
    
    def _get_feature_dim(self):
        """Get the dimension of extracted features"""
        # DenseNet121 outputs 1024 features, DenseNet161 outputs 2208
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 32, 32).to(self.device)
            features = self.feature_extractor(dummy_input)
            pooled = self.global_pool(features)
            return pooled.view(pooled.size(0), -1).shape[1]
    
    def extract_features(self, dataloader):
        """
        Extract features from a dataloader
        
        Args:
            dataloader: PyTorch DataLoader containing images
            
        Returns:
            features: numpy array of extracted features
            labels: numpy array of corresponding labels
        """
        print("⏱️  Extracting features...")
        start_time = time.time()
        
        all_features = []
        all_labels = []
        
        total_batches = len(dataloader)
        batch_times = []
        
        with torch.no_grad():  # Disable gradient computation for efficiency
            for batch_idx, (images, labels) in enumerate(dataloader):
                batch_start = time.time()
                
                images = images.to(self.device)
                
                # Extract features using DenseNet
                features = self.feature_extractor(images)
                
                # Apply global average pooling to get fixed-size vectors
                pooled_features = self.global_pool(features)
                
                # Flatten to 1D vectors
                flattened = pooled_features.view(pooled_features.size(0), -1)
                
                # Move to CPU and convert to numpy
                all_features.append(flattened.cpu().numpy())
                all_labels.append(labels.numpy())
                
                batch_time = time.time() - batch_start
                batch_times.append(batch_time)
                
                if batch_idx % 10 == 0:
                    avg_batch_time = np.mean(batch_times[-10:])  # Average of last 10 batches
                    print(f"   Processed batch {batch_idx + 1}/{total_batches} "
                          f"(avg: {avg_batch_time:.3f}s/batch)")
        
        # Concatenate all batches
        concat_start = time.time()
        features = np.vstack(all_features)
        labels = np.concatenate(all_labels)
        concat_time = time.time() - concat_start
        
        total_time = time.time() - start_time
        avg_batch_time = np.mean(batch_times)
        
        print(f"   Data concatenation took: {concat_time:.3f} seconds")
        print(f"   Average batch processing: {avg_batch_time:.3f} seconds")
        print(f"✅ Feature extraction completed in: {total_time:.2f} seconds")
        print(f"   Extracted {features.shape[0]} feature vectors of {features.shape[1]} dimensions\n")
        
        return features, labels

def create_cifar10_subset(num_samples_per_class=100, root='./data', seed=42):
    print("⏱️  Creating CIFAR-10 subset...")
    t0 = time.time()

    rng = np.random.default_rng(seed)

    # Define transform (used only when samples are actually loaded by the DataLoader)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Load datasets (download if not present; cheap when cached)
    d0 = time.time()
    train_dataset = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
    test_dataset  = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=transform)
    print(f"   Dataset download/loading took: {time.time()-d0:.2f} seconds")

    # Use targets (label array) instead of enumerating items
    train_targets = np.array(train_dataset.targets)
    test_targets  = np.array(test_dataset.targets)

    train_indices = np.concatenate([
        rng.choice(np.where(train_targets == c)[0],
                   size=min(num_samples_per_class, (train_targets == c).sum()),
                   replace=False)
        for c in range(10)
    ])

    test_indices = np.concatenate([
        rng.choice(np.where(test_targets == c)[0],
                   size=min(20, (test_targets == c).sum()),
                   replace=False)
        for c in range(10)
    ])

    train_subset = Subset(train_dataset, train_indices.tolist())
    test_subset  = Subset(test_dataset,  test_indices.tolist())

    print(f"   Subset creation took: {time.time()-d0:.2f} seconds total")
    print(f"Created training subset with {len(train_subset)} samples")
    print(f"Created test subset with {len(test_subset)} samples")
    print(f"✅ Dataset preparation completed in: {time.time()-t0:.2f} seconds\n")

    class_names = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
    return train_subset, test_subset, class_names


def visualize_features(features, labels, class_names, method='pca', save_path='./plots'):
    """
    Visualize high-dimensional features in 2D using PCA or t-SNE
    
    Args:
        features: Feature vectors
        labels: Corresponding labels
        class_names: Names of classes
        method: 'pca' or 'tsne'
        save_path: Directory to save the plot
    """
    print(f"⏱️  Applying {method.upper()} for visualization...")
    start_time = time.time()
    
    # Create save directory if it doesn't exist
    import os
    os.makedirs(save_path, exist_ok=True)
    
    if method == 'pca':
        reducer = PCA(n_components=2)
    elif method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=30)
    else:
        raise ValueError("Method must be 'pca' or 'tsne'")
    
    # Reduce dimensions
    reduction_start = time.time()
    features_2d = reducer.fit_transform(features)
    reduction_time = time.time() - reduction_start
    print(f"   Dimensionality reduction took: {reduction_time:.2f} seconds")
    
    # Create scatter plot
    plot_start = time.time()
    plt.figure(figsize=(12, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for i in range(10):
        mask = labels == i
        plt.scatter(features_2d[mask, 0], features_2d[mask, 1], 
                   c=[colors[i]], label=class_names[i], alpha=0.6)
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title(f'CIFAR-10 Features Visualization ({method.upper()})')
    plt.xlabel('Component 1')
    plt.ylabel('Component 2')
    plt.tight_layout()
    
    # Save the plot instead of showing it
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"cifar10_features_{method}_{timestamp}.png"
    filepath = os.path.join(save_path, filename)
    
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()  # Close the figure to free memory
    
    plot_time = time.time() - plot_start
    total_time = time.time() - start_time
    
    print(f"   Plotting took: {plot_time:.3f} seconds")
    print(f"   Plot saved to: {filepath}")
    print(f"✅ Visualization completed in: {total_time:.2f} seconds")
    
    if method == 'pca':
        print(f"Explained variance ratio: {reducer.explained_variance_ratio_}")
        print(f"Total variance explained: {sum(reducer.explained_variance_ratio_):.3f}")
    print()
    
    return filepath  # Return the saved file path

def save_features_to_csv(features, labels, class_names, filename_prefix, save_path='./features'):
    """
    Save extracted features and labels to CSV files
    
    Args:
        features: Feature vectors (numpy array)
        labels: Corresponding labels (numpy array)
        class_names: List of class names
        filename_prefix: Prefix for the filename (e.g., 'train', 'test')
        save_path: Directory to save the CSV files
    
    Returns:
        dict: Paths to saved files
    """
    print(f"⏱️  Saving {filename_prefix} features to CSV...")
    start_time = time.time()
    
    # Create save directory if it doesn't exist
    import os
    import pandas as pd
    os.makedirs(save_path, exist_ok=True)
    
    # Create timestamp for unique filenames
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # Prepare the data
    # Convert labels to class names for better readability
    label_names = [class_names[label] for label in labels]
    
    # Create feature column names
    feature_cols = [f'feature_{i:04d}' for i in range(features.shape[1])]
    
    # Method 1: Save features with metadata in one file
    combined_filename = f"{filename_prefix}_features_with_labels_{timestamp}.csv"
    combined_filepath = os.path.join(save_path, combined_filename)
    
    # Create DataFrame with features and labels
    feature_df = pd.DataFrame(features, columns=feature_cols)
    feature_df['label_index'] = labels
    feature_df['label_name'] = label_names
    feature_df['sample_id'] = range(len(features))
    
    # Reorder columns to put metadata first
    cols = ['sample_id', 'label_index', 'label_name'] + feature_cols
    feature_df = feature_df[cols]
    
    # Save combined file
    feature_df.to_csv(combined_filepath, index=False)
    
    # Method 2: Save features only (for easy loading into ML algorithms)
    features_only_filename = f"{filename_prefix}_features_only_{timestamp}.csv"
    features_only_filepath = os.path.join(save_path, features_only_filename)
    
    features_only_df = pd.DataFrame(features, columns=feature_cols)
    features_only_df.to_csv(features_only_filepath, index=False)
    
    # Method 3: Save labels separately
    labels_filename = f"{filename_prefix}_labels_{timestamp}.csv"
    labels_filepath = os.path.join(save_path, labels_filename)
    
    labels_df = pd.DataFrame({
        'sample_id': range(len(labels)),
        'label_index': labels,
        'label_name': label_names
    })
    labels_df.to_csv(labels_filepath, index=False)
    
    # Calculate file sizes
    combined_size = os.path.getsize(combined_filepath) / (1024 * 1024)  # MB
    features_size = os.path.getsize(features_only_filepath) / (1024 * 1024)  # MB
    labels_size = os.path.getsize(labels_filepath) / (1024 * 1024)  # MB
    
    save_time = time.time() - start_time
    
    print(f"   Combined file saved: {combined_filepath} ({combined_size:.2f} MB)")
    print(f"   Features file saved: {features_only_filepath} ({features_size:.2f} MB)")
    print(f"   Labels file saved:   {labels_filepath} ({labels_size:.2f} MB)")
    print(f"✅ Feature saving completed in: {save_time:.3f} seconds\n")
    
    return {
        'combined': combined_filepath,
        'features_only': features_only_filepath,
        'labels': labels_filepath,
        'info': {
            'num_samples': len(features),
            'num_features': features.shape[1],
            'file_sizes_mb': {
                'combined': combined_size,
                'features_only': features_size,
                'labels': labels_size
            }
        }
    }
def analyze_features(features, labels, class_names):
    """
    Perform basic analysis of extracted features
    """
    print("⏱️  Analyzing extracted features...")
    start_time = time.time()

    print("\n=== Feature Analysis ===")
    print(f"Feature shape: {features.shape}")
    print(f"Feature mean: {np.mean(features):.4f}")
    print(f"Feature std: {np.std(features):.4f}")
    print(f"Feature range: [{np.min(features):.4f}, {np.max(features):.4f}]")

    # class means (10 CIFAR-10 classes)
    class_means = np.array([features[labels == i].mean(axis=0) for i in range(10)])

    from scipy.spatial.distance import pdist, squareform
    distances = squareform(pdist(class_means, metric='euclidean'))

    # most similar / dissimilar
    np.fill_diagonal(distances, np.inf)
    i_min, j_min = np.unravel_index(np.argmin(distances), distances.shape)
    print(f"\nMost similar classes: {class_names[i_min]} - {class_names[j_min]}: {distances[i_min, j_min]:.4f}")

    np.fill_diagonal(distances, -np.inf)
    i_max, j_max = np.unravel_index(np.argmax(distances), distances.shape)
    print(f"Most dissimilar classes: {class_names[i_max]} - {class_names[j_max]}: {distances[i_max, j_max]:.4f}")

    total_time = time.time() - start_time
    print(f"\n✅ Feature analysis completed in: {total_time:.2f} seconds\n")


def main():
    """
    Main function to demonstrate DenseNet feature extraction
    """
    print("🚀 === DenseNet Feature Extraction on CIFAR-10 === 🚀")
    overall_start = time.time()
    
    # Step 1: Create CIFAR-10 subset
    print("\n📁 Step 1: Creating CIFAR-10 subset...")
    step1_start = time.time()
    train_subset, test_subset, class_names = create_cifar10_subset(num_samples_per_class=100)
    step1_time = time.time() - step1_start
    
    # Step 2: Create data loaders
    print("🔄 Step 2: Creating data loaders...")
    step2_start = time.time()
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_subset, batch_size=32, shuffle=False)
    step2_time = time.time() - step2_start
    print(f"✅ Data loaders created in: {step2_time:.3f} seconds\n")
    
    # Step 3: Initialize feature extractor
    print("🧠 Step 3: Initializing DenseNet feature extractor...")
    step3_start = time.time()
    extractor = DenseNetFeatureExtractor(model_name='densenet121', pretrained=True)
    step3_time = time.time() - step3_start
    
    # Step 4: Extract features
    print("🔍 Step 4: Extracting features from training data...")
    step4_start = time.time()
    train_features, train_labels = extractor.extract_features(train_loader)
    step4_time = time.time() - step4_start
    
    print("🔍 Step 5: Extracting features from test data...")
    step5_start = time.time()
    test_features, test_labels = extractor.extract_features(test_loader)
    step5_time = time.time() - step5_start
    
    # Step 6: Save features to CSV
    print("💾 Step 6: Saving features to CSV files...")
    step6_start = time.time()
    train_csv_paths = save_features_to_csv(train_features, train_labels, class_names, 'train')
    test_csv_paths = save_features_to_csv(test_features, test_labels, class_names, 'test')
    step6_time = time.time() - step6_start
    
    # Step 7: Analyze features
    print("📊 Step 7: Analyzing extracted features...")
    step7_start = time.time()
    analyze_features(train_features, train_labels, class_names)
    step7_time = time.time() - step7_start
    
    # Step 8: Visualize features
    print("📈 Step 8: Visualizing features...")
    step8_start = time.time()
    plot_path = visualize_features(train_features, train_labels, class_names, method='pca')
    step8_time = time.time() - step8_start
    
    # Optional: t-SNE visualization (takes longer)
    # tsne_plot_path = visualize_features(train_features, train_labels, class_names, method='tsne')
    
    # Overall timing summary
    overall_time = time.time() - overall_start
    
    print("🎯 === TIMING SUMMARY ===")
    print(f"Step 1 - Dataset preparation:     {step1_time:.2f} seconds")
    print(f"Step 2 - DataLoader creation:     {step2_time:.3f} seconds")
    print(f"Step 3 - Model initialization:    {step3_time:.2f} seconds")
    print(f"Step 4 - Train feature extraction:{step4_time:.2f} seconds")
    print(f"Step 5 - Test feature extraction: {step5_time:.2f} seconds")
    print(f"Step 6 - Save features to CSV:    {step6_time:.2f} seconds")
    print(f"Step 7 - Feature analysis:        {step7_time:.2f} seconds")
    print(f"Step 8 - Visualization:           {step8_time:.2f} seconds")
    print(f"{'='*45}")
    print(f"🏁 TOTAL EXECUTION TIME:          {overall_time:.2f} seconds")
    
    # Performance insights
    images_per_second_train = len(train_subset) / step4_time
    images_per_second_test = len(test_subset) / step5_time
    print(f"\n📈 PERFORMANCE METRICS:")
    print(f"Training images processed:    {images_per_second_train:.1f} images/second")
    print(f"Test images processed:        {images_per_second_test:.1f} images/second")
    print(f"Plot saved to:                {plot_path}")
    print(f"Train CSV saved to:           {train_csv_paths['combined']}")
    print(f"Test CSV saved to:            {test_csv_paths['combined']}")
    
    print("\n🎉 === Feature extraction completed! ===")
    
    # Return features for further use
    return {
        'train_features': train_features,
        'train_labels': train_labels,
        'test_features': test_features,
        'test_labels': test_labels,
        'class_names': class_names,
        'csv_paths': {
            'train': train_csv_paths,
            'test': test_csv_paths
        },
        'plot_path': plot_path,
        'timing': {
            'dataset_prep': step1_time,
            'dataloader': step2_time,
            'model_init': step3_time,
            'train_extraction': step4_time,
            'test_extraction': step5_time,
            'csv_saving': step6_time,
            'analysis': step7_time,
            'visualization': step8_time,
            'total': overall_time
        }
    }
    
    # Optional: t-SNE visualization (takes longer)
    # visualize_features(train_features, train_labels, class_names, method='tsne')
    
    print("\n=== Feature extraction completed! ===")
    
    # Return features for further use
    return {
        'train_features': train_features,
        'train_labels': train_labels,
        'test_features': test_features,
        'test_labels': test_labels,
        'class_names': class_names
    }

if __name__ == "__main__":
    # Install required packages if not already installed
    # pip install torch torchvision matplotlib scikit-learn scipy pandas
    
    results = main()