import pandas as pd, os
for name in ["data/clean_resume_data.csv","data/emed_careers_eu.csv"]:
    if not os.path.exists(name):
        print(f"Missing: {name} (put your CSVs under data/)")
        continue
    df = pd.read_csv(name, encoding="utf-8", engine="python")
    print("\n=== FILE:", name, "===")
    print("Columns:", list(df.columns))
    # show top 5 columns by average text length
    def avglen(col):
        try:
            s = df[col].astype(str)
            return (s.str.len().fillna(0)).mean()
        except Exception:
            return -1
    ranked = sorted([(c, int(avglen(c))) for c in df.columns],
                    key=lambda x: x[1], reverse=True)[:5]
    print("Likely text columns by avg length:", ranked)
