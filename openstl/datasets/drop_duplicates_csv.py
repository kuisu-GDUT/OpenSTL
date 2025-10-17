import pandas as pd

def drop_duplicates_csv(input_csv_path, output_csv_path):
    
    df = pd.read_csv(input_csv_path)
    df = df.drop_duplicates(subset=['病历号'], keep='first')
    df.to_csv(output_csv_path, index=False, encoding="gbk")

def merge_csv(input_csv_path1, input_csv_path2, output_csv_path):
    df1 = pd.read_csv(input_csv_path1, encoding="gbk")
    df2 = pd.read_csv(input_csv_path2, encoding="utf-8")

    df1['病历号'] = df1['病历号'].astype(str)
    df2['病历号'] = df2['病历号'].astype(str)
    
    merged_df = pd.merge(df1, df2, on='病历号', how='inner')
    merged_df.to_csv(output_csv_path, index=False, encoding="gbk")


def main():
    # input_csv_path = "/home/sukui/01.data/02.embryo_images/embryo_vedio_anno/F0/SNP.clinical.2018-2025.csv"  # Replace with your input CSV file path
    # output_csv_path = "/home/sukui/01.data/02.embryo_images/embryo_vedio_anno/F0/SNP.clinical.2018-2025.dropout.csv"  # Replace with your desired output CSV file path
    # drop_duplicates_csv(input_csv_path, output_csv_path)

    # merge
    input_csv_path1 = "/home/sukui/01.data/02.embryo_images/embryo_vedio_anno/F0/SNP.clinical.2018-2025.dropout.csv"
    input_csv_path2 = "/home/sukui/01.data/02.embryo_images/embryo_vedio_anno/F0/embryo_vedio.dropout.csv"
    output_csv_path = "/home/sukui/01.data/02.embryo_images/embryo_vedio_anno/F0/SNP.clinical.2018-2025.embryo_vedio.merge.csv"
    merge_csv(input_csv_path1, input_csv_path2, output_csv_path)


if __name__ == "__main__":
    main()