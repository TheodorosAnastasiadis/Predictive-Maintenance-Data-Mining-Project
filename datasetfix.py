import os
import pandas as pd

print("Files in cwd:", os.listdir('.'))
df = pd.read_csv('ai4i2020.csv')
df = df.drop_duplicates()

df_clean = df.drop(columns=['UDI', 'Product ID', 'RNF']) #time sto dataset pou den voithne sthn provlepsi
df_clean['Type'] = df_clean['Type'].map({'L': 0, 'M': 1, 'H': 2}.get) #metatropi type apo string se arithous

#Oria kataskeyasth
LIMIT_TOOL_WEAR = 240.0
LIMIT_TEMP_MAX  = 313.0
LIMIT_TORQUE    = 65.0
LIMIT_RPM       = 2800.0

df_clean['P1_Wear_Ratio']   = (df_clean['Tool wear [min]'] / LIMIT_TOOL_WEAR).round(3)
df_clean['P2_Temp_Diff']    = (df_clean['Process temperature [K]'] - df_clean['Air temperature [K]']).round(2)
df_clean['P2_Temp_Ratio']   = (df_clean['Process temperature [K]'] / LIMIT_TEMP_MAX).round(3)
df_clean['P3_Torque_Ratio'] = (df_clean['Torque [Nm]'] / LIMIT_TORQUE).round(3)
df_clean['P3_RPM_Ratio']    = (df_clean['Rotational speed [rpm]'] / LIMIT_RPM).round(3)

def assign_part_failure(row):
    if row['TWF'] == 1:
        return 1
    elif row['HDF'] == 1:
        return 2
    elif row['PWF'] == 1 or row['OSF'] == 1:
        return 3
    else:
        return 0

df_clean['Target_Part'] = df_clean.apply(assign_part_failure, axis=1)
df_final = df_clean.drop(columns=['Machine failure', 'TWF', 'HDF', 'PWF', 'OSF'])

df_final.to_csv('ai4i2020_cleaned.csv', index=False)
print("Successfully exported ai4i2020_cleaned.csv at:", os.path.abspath('ai4i2020_cleaned.csv'), df_final.shape)
