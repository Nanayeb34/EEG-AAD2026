import os
import argparse
import requests
import time
import py7zr
from pathlib import Path
from tqdm import tqdm

def download_file(url: str, output_path: Path, email: str = None, institution: str = None):
    """Download a single file with progress tracking."""
    if output_path.exists():
        print(f"File {output_path.name} already exists, skipping download.")
        return

    print(f"Starting download of {output_path.name}...")
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    
    data = {}
    if email and institution:
        data = {
            'email': email,
            'institution': institution
        }

    try:
        # Try GET first
        response = requests.get(url, headers=headers, stream=True, timeout=30)
        
        # If GET fails/redirects to something that needs POST (unlikely for direct links but good to have)
        if response.status_code != 200:
             print(f"GET failed with status {response.status_code}, trying POST...")
             response = requests.post(url, headers=headers, data=data, stream=True, timeout=30)

        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024 * 1024 # 1MB
        
        with open(output_path, 'wb') as f, tqdm(
            desc=output_path.name,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(block_size):
                size = f.write(data)
                bar.update(size)
                
    except Exception as e:
        print(f"Error downloading {output_path.name}: {str(e)}")
        if output_path.exists():
            output_path.unlink()
        raise

def extract_file(archive_path: Path, extract_to: Path):
    """Extract 7z archive."""
    print(f"Extracting {archive_path.name} to {extract_to}...")
    
    try:
        with py7zr.SevenZipFile(archive_path, 'r') as archive:
            archive.extractall(path=extract_to)
        print(f"Successfully extracted {archive_path.name}")
    except Exception as e:
        print(f"Error extracting {archive_path.name}: {str(e)}")
        raise

def main():
    parser = argparse.ArgumentParser(description="Download and extract EEG-AAD datasets.")
    parser.add_argument("--output-dir", type=str, default="./data", help="Directory to save datasets")
    parser.add_argument("--email", type=str, default="nana.sam@ashesi.edu.gh", help="Email for download registration")
    parser.add_argument("--institution", type=str, default="Ashesi University", help="Institution for download registration")
    parser.add_argument("--skip-download", action="store_true", help="Skip download and only extract")
    parser.add_argument("--skip-extract", action="store_true", help="Skip extraction")
    
    args = parser.parse_args()
    
    base_dir = Path(args.output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    
    files = [
        ("https://iiphci.ahu.edu.cn/resource/EEG-AAD_audio_only.7z", "EEG-AAD_audio_only.7z", "EEG-AAD_audio-only_part1"),
        ("https://iiphci.ahu.edu.cn/resource/EEG-AAD_audio_only_2.7z", "EEG-AAD_audio_only_2.7z", "EEG-AAD_audio-only_part2"),
        ("https://iiphci.ahu.edu.cn/resource/EEG-AAD_audio_visual.7z", "EEG-AAD_audio_visual.7z", "EEG-AAD_audio_visual"),
        ("https://iiphci.ahu.edu.cn/resource/Testset_audio_visual.7z", "EEG-AAD_Testset_audio_visual.7z", "EEG-AAD_Testset_audio_visual"),
    ]
    
    for url, filename, extract_folder in files:
        file_path = base_dir / filename
        
        if not args.skip_download:
            download_file(url, file_path, args.email, args.institution)
            
        if not args.skip_extract:
            extract_path = base_dir / extract_folder
            if extract_path.exists():
                print(f"Extraction folder {extract_path} already exists, skipping extraction.")
            elif file_path.exists():
                extract_file(file_path, base_dir) # Extract to base_dir, 7z usually contains the folder
                
                # Rename if necessary (some archives might not have the exact folder name we want)
                # But based on original script, we expect specific folder names.
                # Let's verify structure after extraction if needed.
            else:
                print(f"Archive {filename} not found, cannot extract.")

if __name__ == "__main__":
    main()
