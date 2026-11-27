from pipeline.atlas_info import get_atlas_info

df = get_atlas_info()

print(df.to_string(index=False))
print("\nNumber of ROIs:", len(df))