import sys
import os

sys.path.append(r"c:\Users\ranga\OneDrive\Desktop\mindai")
from memory.vector_rag import VectorMemory

def clean():
    vm = VectorMemory()
    col = vm.col
    if col.count() == 0:
        print("Empty db")
        return
        
    res = col.get()
    ids = res["ids"]
    docs = res["documents"]
    
    ids_to_del = []
    for id_val, doc_val in zip(ids, docs):
        if doc_val and doc_val.startswith("[SYSTEM:"):
            ids_to_del.append(id_val)
            
    if ids_to_del:
        print(f"Deleting {len(ids_to_del)} error items from vector memory...")
        col.delete(ids=ids_to_del)
        print("Vector memory cleaned successfully.")
    else:
        print("No error strings found to clean.")

if __name__ == "__main__":
    clean()
