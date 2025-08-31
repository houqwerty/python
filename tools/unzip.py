import zipfile
import os
with zipfile.ZipFile(r'D:\project\python\data\titanic.zip', 'r') as zip_ref:
    zip_ref.extractall(r'D:\project\python\data\titanic')