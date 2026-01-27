"""
Simple folder deletion utility for Google Colab
Just change the path below and run the file!
"""

import shutil
import os

# ============================================================
# CHANGE THIS PATH
# ============================================================
FOLDER_PATH = '/content/data'  # Folder to delete
# ============================================================


def delete_folder():
    """Delete the folder and all its contents"""
    try:
        if os.path.exists(FOLDER_PATH):
            print(f"Deleting folder: {FOLDER_PATH}")
            print("-" * 50)
            
            shutil.rmtree(FOLDER_PATH)
            
            print("✓ Done!")
            print(f"Folder deleted: {FOLDER_PATH}")
        else:
            print(f"⚠️  Folder not found: {FOLDER_PATH}")
            
    except Exception as e:
        print(f"❌ Error: {e}")


# Run automatically when imported
if __name__ == "__main__":
    print("Run this in Colab:")
    print("  from utils.delete_folder import delete_folder")
    print("  delete_folder()")
