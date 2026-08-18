#!/usr/bin/env python3
import argparse
from pathlib import Path
from src.inference import restore_directory

def main():
    parser = argparse.ArgumentParser(description='ChipTruth KLA inference entry point')
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    if not args.input_dir.exists():
        raise FileNotFoundError(f'Input directory not found: {args.input_dir}')
    restore_directory(args.input_dir, args.output_dir)

if __name__ == '__main__':
    main()
