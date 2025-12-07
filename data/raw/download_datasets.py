"""
Script to download datasets from Google Drive folder.

This script downloads all files from the shared Google Drive folder:
https://drive.google.com/drive/folders/1nUEa87pibsMX19ogn4NobQiVXsg2OqoM?usp=sharing
"""

import os
import sys
import time
from pathlib import Path

try:
    import gdown
except ImportError:
    print("Error: gdown is not installed. Please install it with: pip install gdown")
    sys.exit(1)


# Google Drive folder ID
FOLDER_ID = "1nUEa87pibsMX19ogn4NobQiVXsg2OqoM"

# Get the script directory and set output directory
SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "datasets"

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def download_folder(folder_id: str, output_dir: Path, max_retries: int = 3) -> None:
    """
    Download all files from a Google Drive folder with retry logic.
    
    Args:
        folder_id: Google Drive folder ID
        output_dir: Directory to save downloaded files
        max_retries: Maximum number of retry attempts
    """
    print(f"Downloading files from Google Drive folder: {folder_id}")
    print(f"Output directory: {output_dir}")
    print("-" * 60)
    
    # Construct the folder URL
    folder_url = f"https://drive.google.com/drive/folders/{folder_id}"
    
    # Clean up any partial download files
    cleanup_partial_files(output_dir)
    
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\nAttempt {attempt}/{max_retries}...")
            
            # Download the entire folder
            # Try with cookies first (better for large files and SSL issues)
            gdown.download_folder(
                folder_url,
                output=str(output_dir),
                quiet=False,
                use_cookies=True,  # Use cookies to help with SSL/authentication
                remaining_ok=True,  # Continue even if some files fail
            )
            print("-" * 60)
            print("✓ Download completed successfully!")
            print(f"Files saved to: {output_dir}")
            return
            
        except Exception as e:
            error_msg = str(e)
            print(f"\nAttempt {attempt} failed: {error_msg}")
            
            # Check if it's an SSL error
            if "SSL" in error_msg or "decryption" in error_msg.lower():
                print("SSL error detected. This may be due to network issues.")
                if attempt < max_retries:
                    wait_time = 2 ** attempt  # Exponential backoff
                    print(f"Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                    continue
                else:
                    print("\nTrying alternative method without cookies...")
                    try:
                        gdown.download_folder(
                            folder_url,
                            output=str(output_dir),
                            quiet=False,
                            use_cookies=False,
                            remaining_ok=True,
                        )
                        print("✓ Download completed with alternative method!")
                        return
                    except Exception as e2:
                        print(f"Alternative method also failed: {e2}")
            
            # If it's the last attempt, raise the error
            if attempt == max_retries:
                print("\nAll download attempts failed.")
                print("Possible solutions:")
                print("1. Check your internet connection")
                print("2. Ensure the folder is publicly accessible")
                print("3. Try running the script again later")
                print("4. Manually download files from the Google Drive link")
                raise
    
    # Clean up partial files on failure
    cleanup_partial_files(output_dir)


def cleanup_partial_files(output_dir: Path) -> None:
    """Remove partial download files (files ending with .part)."""
    for file in output_dir.glob("*.part"):
        try:
            print(f"Removing partial file: {file.name}")
            file.unlink()
        except Exception as e:
            print(f"Warning: Could not remove {file.name}: {e}")


def main():
    """Main function to run the download script."""
    print("=" * 60)
    print("Google Drive Dataset Downloader")
    print("=" * 60)
    print()
    
    try:
        download_folder(FOLDER_ID, OUTPUT_DIR)
        
        # List downloaded files
        print("\nDownloaded files:")
        for file in sorted(OUTPUT_DIR.glob("*")):
            if file.is_file() and not file.name.startswith("."):
                size_mb = file.stat().st_size / (1024 * 1024)
                print(f"  - {file.name} ({size_mb:.2f} MB)")
        
    except KeyboardInterrupt:
        print("\n\nDownload interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

