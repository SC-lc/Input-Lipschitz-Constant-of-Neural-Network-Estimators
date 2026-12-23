import rpy2.robjects as robjects
from rpy2.robjects import pandas2ri
import pandas as pd

def explore_rdata_structure():
    
    rdata_path = "./data/datahao/data2008.Rdata"
    
    try:
        pandas2ri.activate()
        
        # Load the RData file
        robjects.r['load'](rdata_path)
        
        # Retrieve all objects stored in the R workspace
        obj_names = list(robjects.r['ls']())
        print(f"Found {len(obj_names)} object(s): {obj_names}")
        
        for obj_name in obj_names:
            print(f"\n{'='*50}")
            print(f"Analyzing object: {obj_name}")
            print(f"{'='*50}")
            
            robj = robjects.r[obj_name]
            
            # Display basic information
            print(f"R object type: {type(robj)}")
            print(f"Length: {len(robj)}")

            # Attempt multiple conversion strategies
            try:
                # Method 1: direct conversion
                df = pandas2ri.ri2py(robj)
                print(f"✓ Successfully converted to a DataFrame.")
                print(f"  Shape: {df.shape}")
                print(f"  Column names: {list(df.columns)}")
                print(f"  First three rows:")
                print(df.head(3))
                
                csv_path = f"./data/datahao/{obj_name}_converted.csv"
                df.to_csv(csv_path, index=False)
                print(f"Saved to: {csv_path}")
                
            except Exception as e1:
                print(f"✗ Direct conversion failed: {e1}")
                
                # Method 2: attempt element-level inspection
                try:
                    if hasattr(robj, 'names'):
                        print(f"The object has a names attribute: {list(robj.names)}")
                    
                    if len(robj) > 0:
                        first_elem = robj[0]
                        print(f"Type of the first element: {type(first_elem)}, value: {first_elem}")
                except Exception as e2:
                    print(f"✗ Element-level inspection failed: {e2}")
                    
    except Exception as e:
        print(f"Load the RData file.失败: {e}")

if __name__ == "__main__":
    explore_rdata_structure()