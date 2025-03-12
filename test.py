import glob
import os

script_dir = os.path.dirname(os.path.abspath(__file__))  # Get the script's directory
base_dir = os.path.join(script_dir, "Malaria_Model_Prediction/data/precipitation")

precipitation_files = glob.glob(os.path.join(base_dir, "wc2.1_10m_prec_0[2-9].tif")) + \
                      glob.glob(os.path.join(base_dir, "wc2.1_10m_prec_1[0-2].tif"))

print(precipitation_files)
