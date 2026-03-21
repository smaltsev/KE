#!/usr/bin/env python3
"""
Glossary Processing Script
Extracts translation pairs from various file formats (DOCX, XLSX, RTF)
Uses Ollama for intelligent structure detection and extraction
"""

import json
import os
import sys
from pathlib import Path
from typing import List, Dict, Any
import requests
from datetime import datetime

# File format handlers
try:
    import openpyxl
    from openpyxl import load_workbook
except ImportError:
    print("Installing openpyxl...")
    os.system(f"{sys.executable} -m pip install openpyxl")
    import openpyxl
    from openpyxl import load_workbook

try:
    from striprtf.striprtf import rtf_to_text
except ImportError:
    print("Installing striprtf...")
    os.system(f"{sys.executable} -m pip install striprtf")
    from striprtf.striprtf import rtf_to_text

try:
    from docx import Document
except ImportError:
    print("Installing python-docx...")
    os.system(f"{sys.executable} -m pip install python-docx")
    from docx import Document


class GlossaryProcessor:
    def __init__(self, glossaries_folder: str, output_file: str = "translation_dictionary.json", 
                 ollama_url: str = "http://localhost:11434", model: str = "qwen3:8b"):
        self.glossaries_folder = Path(glossaries_folder)
        self.output_file = output_file
        self.ollama_url = ollama_url
        self.model = model
        self.translations = []
        self.processed_count = 0
        
    def save_progress(self):
        """Save current progress to JSON file"""
        with open(self.output_file, 'w', encoding='utf-8') as f:
            json.dump(self.translations, f, ensure_ascii=False, indent=2)
        print(f"✓ Progress saved: {len(self.translations)} entries")
    
    def call_ollama(self, prompt: str, content: str) -> str:
        """Call local Ollama service for content analysis"""
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": f"{prompt}\n\nContent:\n{content}",
                    "stream": False
                },
                timeout=180  # Increased timeout for large content
            )
            if response.status_code == 200:
                return response.json().get('response', '')
            else:
                print(f"⚠ Ollama error: {response.status_code}")
                return ""
        except requests.exceptions.Timeout:
            print(f"⚠ Ollama timeout (content too large or model slow)")
            return ""
        except Exception as e:
            print(f"⚠ Ollama connection error: {e}")
            return ""
    
    def extract_with_ollama(self, content: str, file_type: str) -> List[Dict[str, str]]:
        """Use Ollama to extract translation pairs from content"""
        prompt = """Extract translation pairs from this glossary. Return ONLY JSON array:
[{"source":"text","translation":"перевод"}]
No other text. If none found, return []"""
        
        # Much smaller chunks to avoid timeout
        max_content = 2000
        response = self.call_ollama(prompt, content[:max_content])
        
        try:
            # Try to extract JSON from response
            start = response.find('[')
            end = response.rfind(']') + 1
            if start != -1 and end > start:
                json_str = response[start:end]
                pairs = json.loads(json_str)
                return pairs if isinstance(pairs, list) else []
        except json.JSONDecodeError:
            print("⚠ Failed to parse Ollama response as JSON")
        
        return []
    
    def extract_pairs_simple(self, rows: List[tuple]) -> List[Dict[str, str]]:
        """Simple heuristic extraction without Ollama for structured data"""
        pairs = []
        
        for row in rows:
            if not row or len(row) < 2:
                continue
            
            # Filter out None and empty cells
            cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
            
            if len(cells) >= 2:
                # Assume first non-empty is source, second is translation
                source = cells[0]
                translation = cells[1]
                
                # Skip header-like rows
                if source.lower() in ['source', 'english', 'term', 'abbreviation', 'en', 'ru']:
                    continue
                
                # Skip very short entries (likely noise)
                if len(source) > 1 and len(translation) > 1:
                    pairs.append({
                        "source": source,
                        "translation": translation
                    })
        
        return pairs

    def process_xlsx(self, file_path: Path) -> List[Dict[str, str]]:
        """Process Excel files"""
        print(f"\n📊 Processing XLSX: {file_path.name}")
        results = []
        
        try:
            wb = load_workbook(file_path, read_only=True, data_only=True)
            
            for sheet_name in wb.sheetnames:
                print(f"  Sheet: {sheet_name}")
                sheet = wb[sheet_name]
                
                # Collect all rows first
                all_rows = []
                for row in sheet.iter_rows(values_only=True):
                    if any(cell for cell in row):  # Skip empty rows
                        all_rows.append(row)
                
                print(f"    Found {len(all_rows)} rows")
                
                # Use simple extraction for structured Excel data
                pairs = self.extract_pairs_simple(all_rows)
                
                results.extend(pairs)
                self.translations.extend(pairs)
                self.processed_count += len(pairs)
                
                print(f"    Extracted {len(pairs)} pairs")
                self.save_progress()
            
            wb.close()
            
        except Exception as e:
            print(f"⚠ Error processing XLSX: {e}")
        
        return results
    
    def process_rtf(self, file_path: Path) -> List[Dict[str, str]]:
        """Process RTF files"""
        print(f"\n📄 Processing RTF: {file_path.name}")
        results = []
        
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                rtf_content = f.read()
            
            text_content = rtf_to_text(rtf_content)
            lines = text_content.split('\n')
            
            print(f"    Found {len(lines)} lines")
            
            # Process in very small chunks
            chunk_size = 1500  # Smaller chunks
            chunk_lines = []
            total_pairs = 0
            
            for i, line in enumerate(lines):
                chunk_lines.append(line)
                
                if len('\n'.join(chunk_lines)) > chunk_size or i == len(lines) - 1:
                    chunk_text = '\n'.join(chunk_lines)
                    pairs = self.extract_with_ollama(chunk_text, "RTF")
                    
                    if pairs:
                        results.extend(pairs)
                        self.translations.extend(pairs)
                        self.processed_count += len(pairs)
                        total_pairs += len(pairs)
                    
                    if i % 50 == 0:  # Progress update every 50 chunks
                        print(f"    Progress: {i}/{len(lines)} lines, {total_pairs} pairs so far")
                        self.save_progress()
                    
                    chunk_lines = []
            
            print(f"    Extracted {total_pairs} pairs from RTF")
            self.save_progress()
            
        except Exception as e:
            print(f"⚠ Error processing RTF: {e}")
        
        return results
    
    def process_docx(self, file_path: Path) -> List[Dict[str, str]]:
        """Process DOCX files"""
        print(f"\n📝 Processing DOCX: {file_path.name}")
        results = []
        
        try:
            doc = Document(file_path)
            
            # Extract text from tables (most glossaries use tables)
            table_rows = []
            for table in doc.tables:
                for row in table.rows:
                    row_data = tuple(cell.text.strip() for cell in row.cells)
                    table_rows.append(row_data)
            
            if table_rows:
                print(f"    Found {len(table_rows)} table rows")
                pairs = self.extract_pairs_simple(table_rows)
                results.extend(pairs)
                self.translations.extend(pairs)
                self.processed_count += len(pairs)
                print(f"    Extracted {len(pairs)} pairs from tables")
                self.save_progress()
            
            # Extract text from paragraphs if no tables
            if not table_rows:
                paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
                print(f"    Found {len(paragraphs)} paragraphs")
                
                all_content = "\n".join(paragraphs)
                chunk_size = 1500
                
                for i in range(0, len(all_content), chunk_size):
                    chunk = all_content[i:i+chunk_size]
                    pairs = self.extract_with_ollama(chunk, "DOCX")
                    results.extend(pairs)
                    self.translations.extend(pairs)
                    self.processed_count += len(pairs)
                
                print(f"    Extracted {len(results)} pairs from paragraphs")
                self.save_progress()
            
        except Exception as e:
            print(f"⚠ Error processing DOCX: {e}")
        
        return results

    def test_ollama(self) -> bool:
        """Test Ollama connection and model availability"""
        print("🔍 Testing Ollama connection...")
        
        try:
            # Test connection
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
            if response.status_code != 200:
                print(f"✗ Ollama service returned status {response.status_code}")
                return False
            
            print("✓ Ollama service is running")
            
            # Test model with a simple query
            print(f"🧪 Testing model {self.model}...")
            test_response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": "Reply with just 'OK'",
                    "stream": False
                },
                timeout=30
            )
            
            if test_response.status_code == 200:
                print(f"✓ Model {self.model} is working")
                return True
            else:
                print(f"✗ Model test failed with status {test_response.status_code}")
                return False
                
        except requests.exceptions.Timeout:
            print("✗ Ollama connection timed out")
            print("  The model might be loading or the service is slow")
            return False
        except requests.exceptions.ConnectionError:
            print("✗ Cannot connect to Ollama service")
            print("  Make sure Ollama is running: ollama serve")
            print(f"  And the model is pulled: ollama pull {self.model}")
            return False
        except Exception as e:
            print(f"✗ Unexpected error: {e}")
            return False
            return False
    
    def process_all_files(self):
        """Process all glossary files in the folder"""
        print(f"🚀 Starting glossary processing...")
        print(f"📁 Folder: {self.glossaries_folder}")
        print(f"💾 Output: {self.output_file}")
        print(f"🤖 Ollama: {self.ollama_url}")
        print("=" * 60)
        
        # Test Ollama before processing
        if not self.test_ollama():
            print("\n❌ Ollama test failed. Cannot proceed.")
            print("Please fix the issues above and try again.")
            sys.exit(1)
        
        print("=" * 60)
        
        start_time = datetime.now()
        
        # Get all files
        files = list(self.glossaries_folder.glob('*'))
        supported_files = [f for f in files if f.suffix.lower() in ['.xlsx', '.rtf', '.docx']]
        
        print(f"\n📋 Found {len(supported_files)} supported files")
        
        for file_path in supported_files:
            try:
                if file_path.suffix.lower() == '.xlsx':
                    self.process_xlsx(file_path)
                elif file_path.suffix.lower() == '.rtf':
                    self.process_rtf(file_path)
                elif file_path.suffix.lower() == '.docx':
                    self.process_docx(file_path)
                
                print(f"  ✓ Completed: {file_path.name}")
                print(f"  📊 Total entries so far: {len(self.translations)}")
                
            except Exception as e:
                print(f"  ✗ Error with {file_path.name}: {e}")
        
        # Final save
        self.save_progress()
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print("\n" + "=" * 60)
        print(f"✅ Processing complete!")
        print(f"📊 Total entries extracted: {len(self.translations)}")
        print(f"⏱️  Time taken: {duration:.2f} seconds")
        print(f"💾 Output saved to: {self.output_file}")
        print("=" * 60)


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Process glossary files into translation dictionary')
    parser.add_argument('--folder', default='glossaries', help='Folder containing glossary files')
    parser.add_argument('--output', default='translation_dictionary.json', help='Output JSON file')
    parser.add_argument('--ollama-url', default='http://localhost:11434', help='Ollama service URL')
    parser.add_argument('--model', default='qwen3:8b', help='Ollama model to use')
    
    args = parser.parse_args()
    
    processor = GlossaryProcessor(
        glossaries_folder=args.folder,
        output_file=args.output,
        ollama_url=args.ollama_url,
        model=args.model
    )
    
    processor.process_all_files()


if __name__ == "__main__":
    main()
