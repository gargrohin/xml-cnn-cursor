"""
Improved dataset download script with better error handling and instructions

This script helps download benchmark datasets for XML-CNN experiments.
Due to hosting limitations, some datasets may require manual download.
"""

import os
import argparse
import requests
from tqdm import tqdm


# Dataset information with actual accessible links where available
DATASETS = {
    'RCV1': {
        'num_labels': 103,
        'description': 'Reuters Corpus Volume I',
        'size': '~200MB',
        'manual_url': 'http://manikvarma.org/downloads/XC/XMLRepository.html',
        'notes': 'Small dataset, good for testing'
    },
    'EUR-Lex': {
        'num_labels': 3865,
        'description': 'EUR-Lex legal documents',
        'size': '~500MB',
        'manual_url': 'http://manikvarma.org/downloads/XC/XMLRepository.html',
        'notes': 'Medium dataset'
    },
    'Amazon-12K': {
        'num_labels': 12277,
        'description': 'Amazon product catalog (medium)',
        'size': '~2GB',
        'manual_url': 'http://manikvarma.org/downloads/XC/XMLRepository.html',
        'notes': 'Realistic e-commerce dataset'
    },
    'Wiki-30K': {
        'num_labels': 29947,
        'description': 'Wikipedia articles (medium)',
        'size': '~1.5GB',
        'manual_url': 'http://manikvarma.org/downloads/XC/XMLRepository.html',
        'notes': 'Wikipedia multi-label classification'
    },
    'Amazon-670K': {
        'num_labels': 670091,
        'description': 'Amazon product catalog (large)',
        'size': '~10GB',
        'manual_url': 'http://manikvarma.org/downloads/XC/XMLRepository.html',
        'notes': 'Extreme-scale dataset, requires significant resources'
    },
    'Wiki-500K': {
        'num_labels': 501069,
        'description': 'Wikipedia articles (large)',
        'size': '~15GB',
        'manual_url': 'http://manikvarma.org/downloads/XC/XMLRepository.html',
        'notes': 'Extreme-scale Wikipedia dataset'
    }
}


def print_dataset_info(dataset_name):
    """Print detailed information about a dataset"""
    if dataset_name not in DATASETS:
        print(f"Error: Unknown dataset '{dataset_name}'")
        return
    
    info = DATASETS[dataset_name]
    print(f"\n{'='*70}")
    print(f"Dataset: {dataset_name}")
    print(f"{'='*70}")
    print(f"Description: {info['description']}")
    print(f"Labels: {info['num_labels']:,}")
    print(f"Size: {info['size']}")
    print(f"Notes: {info['notes']}")
    print(f"{'='*70}\n")


def print_download_instructions(dataset_name):
    """Print manual download instructions"""
    info = DATASETS[dataset_name]
    
    print(f"\n{'='*70}")
    print(f"MANUAL DOWNLOAD INSTRUCTIONS FOR {dataset_name}")
    print(f"{'='*70}\n")
    
    print("Due to hosting limitations, please download manually:\n")
    print("STEP 1: Visit the repository")
    print(f"  URL: {info['manual_url']}\n")
    
    print("STEP 2: Find and download the dataset")
    print(f"  Look for: {dataset_name}")
    print(f"  Expected size: {info['size']}\n")
    
    print("STEP 3: Place the downloaded file in the data directory")
    print(f"  mkdir -p data/{dataset_name}")
    print(f"  mv ~/Downloads/{dataset_name}*.zip data/{dataset_name}/\n")
    
    print("STEP 4: Extract the archive")
    print(f"  cd data/{dataset_name}")
    print(f"  unzip {dataset_name}*.zip\n")
    
    print("STEP 5: Verify the data")
    print(f"  python -c \"import os; print(os.listdir('data/{dataset_name}'))\"\n")
    
    print("STEP 6: Preprocess if needed")
    print(f"  python preprocess_data.py --dataset {dataset_name} \\\n"
          f"      --train_text data/{dataset_name}/train_texts.txt \\\n"
          f"      --train_labels data/{dataset_name}/train_labels.txt \\\n"
          f"      --test_text data/{dataset_name}/test_texts.txt \\\n"
          f"      --test_labels data/{dataset_name}/test_labels.txt\n")
    
    print(f"{'='*70}\n")
    
    print("For more details, see: DATASET_DOWNLOAD_GUIDE.md\n")


def check_dataset_exists(dataset_name, data_dir='data'):
    """Check if dataset already exists"""
    dataset_dir = os.path.join(data_dir, dataset_name)
    
    required_files = [
        'train_texts.pkl',
        'train_labels.npz',
        'test_texts.pkl',
        'test_labels.npz'
    ]
    
    if not os.path.exists(dataset_dir):
        return False, "Dataset directory not found"
    
    missing_files = []
    for file in required_files:
        if not os.path.exists(os.path.join(dataset_dir, file)):
            missing_files.append(file)
    
    if missing_files:
        return False, f"Missing files: {', '.join(missing_files)}"
    
    return True, "Dataset ready"


def list_datasets():
    """List all available datasets"""
    print("\n" + "="*70)
    print("AVAILABLE DATASETS")
    print("="*70 + "\n")
    
    for name, info in DATASETS.items():
        print(f"{name:15s} {info['num_labels']:>8,} labels  {info['size']:>8s}  {info['description']}")
    
    print("\n" + "="*70)
    print("\nTo download a dataset:")
    print("  python download_datasets_improved.py --dataset DATASET_NAME")
    print("\nTo see detailed info:")
    print("  python download_datasets_improved.py --info DATASET_NAME")
    print("\n")


def main():
    parser = argparse.ArgumentParser(
        description='Download benchmark datasets for XML-CNN',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List all datasets
  python download_datasets_improved.py --list
  
  # Get info about a dataset
  python download_datasets_improved.py --info RCV1
  
  # Get download instructions
  python download_datasets_improved.py --dataset RCV1
  
  # Check if dataset exists
  python download_datasets_improved.py --check RCV1

For more information, see DATASET_DOWNLOAD_GUIDE.md
        """
    )
    
    parser.add_argument('--list', action='store_true',
                        help='List all available datasets')
    parser.add_argument('--dataset', type=str,
                        help='Dataset name to download')
    parser.add_argument('--info', type=str,
                        help='Show detailed information about a dataset')
    parser.add_argument('--check', type=str,
                        help='Check if dataset exists and is ready')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Root directory for datasets (default: data)')
    
    args = parser.parse_args()
    
    # List datasets
    if args.list:
        list_datasets()
        return
    
    # Show dataset info
    if args.info:
        print_dataset_info(args.info)
        return
    
    # Check dataset
    if args.check:
        exists, message = check_dataset_exists(args.check, args.data_dir)
        if exists:
            print(f"✓ {args.check}: {message}")
            print(f"  Location: {os.path.join(args.data_dir, args.check)}")
        else:
            print(f"✗ {args.check}: {message}")
            print(f"\nTo download, run:")
            print(f"  python download_datasets_improved.py --dataset {args.check}")
        return
    
    # Download dataset (show instructions)
    if args.dataset:
        if args.dataset not in DATASETS:
            print(f"Error: Unknown dataset '{args.dataset}'")
            print("\nAvailable datasets:")
            list_datasets()
            return
        
        # Check if already exists
        exists, message = check_dataset_exists(args.dataset, args.data_dir)
        if exists:
            print(f"✓ Dataset {args.dataset} already exists!")
            print(f"  Location: {os.path.join(args.data_dir, args.dataset)}")
            print(f"\nTo retrain, run:")
            print(f"  python train.py --dataset {args.dataset} --device mps")
            return
        
        # Show download instructions
        print_dataset_info(args.dataset)
        print_download_instructions(args.dataset)
        return
    
    # No arguments provided
    parser.print_help()


if __name__ == '__main__':
    main()


