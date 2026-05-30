import pandas as pd
import numpy as np

def profile_dataframe(df: pd.DataFrame) -> dict:
    """
    Analyzes the uploaded pandas DataFrame and extracts key profiling metadata.
    
    Parameters:
        df (pd.DataFrame): The DataFrame to profile.
        
    Returns:
        dict: A dictionary containing:
            - shape: tuple (rows, cols)
            - total_cells: int
            - memory_usage_mb: float
            - columns_summary: pd.DataFrame (types, missing, unique, etc.)
            - numerical_summary: pd.DataFrame or None (describe() results)
            - categorical_summary: pd.DataFrame or None (describe() results)
            - missing_percentage: float (overall percentage of missing cells)
            - duplicates_count: int
    """
    if df is None or df.empty:
        return {}
    
    # 1. Shape and basic stats
    rows, cols = df.shape
    total_cells = rows * cols
    
    # Memory usage in MB
    memory_usage_bytes = df.memory_usage(deep=True).sum()
    memory_usage_mb = round(memory_usage_bytes / (1024 * 1024), 2)
    
    # Duplicates count
    duplicates_count = int(df.duplicated().sum())
    
    # 2. Columns Metadata
    col_names = df.columns.tolist()
    col_types = df.dtypes.astype(str).tolist()
    missing_counts = df.isnull().sum().tolist()
    missing_pcts = [round((cnt / rows) * 100, 2) for cnt in missing_counts]
    unique_counts = df.nunique().tolist()
    
    # Build a nice structured DataFrame for columns overview
    columns_summary = pd.DataFrame({
        "Column Name": col_names,
        "Data Type": col_types,
        "Missing Values": missing_counts,
        "Missing %": missing_pcts,
        "Unique Values": unique_counts
    })
    
    # Overall missing percentage
    total_missing = sum(missing_counts)
    missing_percentage = round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0.0
    
    # 3. Statistical Summaries
    # Numerical summaries
    numerical_df = df.select_dtypes(include=[np.number])
    if not numerical_df.empty:
        numerical_summary = numerical_df.describe().transpose().reset_index()
        numerical_summary = numerical_summary.rename(columns={"index": "Column Name"})
        # Round numerical columns for display aesthetics
        for col in numerical_summary.columns:
            if col != "Column Name":
                numerical_summary[col] = numerical_summary[col].apply(
                    lambda val: round(val, 2) if pd.notnull(val) and isinstance(val, (int, float)) else val
                )
    else:
        numerical_summary = None
        
    # Categorical/Object summaries
    categorical_df = df.select_dtypes(include=["object", "category", "bool"])
    if not categorical_df.empty:
        categorical_summary = categorical_df.describe().transpose().reset_index()
        categorical_summary = categorical_summary.rename(columns={"index": "Column Name"})
    else:
        categorical_summary = None
        
    return {
        "shape": (rows, cols),
        "rows": rows,
        "cols": cols,
        "total_cells": total_cells,
        "memory_usage_mb": memory_usage_mb,
        "duplicates_count": duplicates_count,
        "columns_summary": columns_summary,
        "numerical_summary": numerical_summary,
        "categorical_summary": categorical_summary,
        "missing_percentage": missing_percentage
    }

def get_schema_summary(df: pd.DataFrame) -> str:
    """
    Generates a concise textual schema description to inject into the LLM system prompt.
    """
    if df is None or df.empty:
        return "DataFrame is empty."
        
    summary_lines = []
    summary_lines.append(f"DataFrame dimensions: {df.shape[0]} rows, {df.shape[1]} columns")
    summary_lines.append("\nColumn Schemas (Name, Data Type, Unique Count, Missing Count):")
    
    for col in df.columns:
        dtype = str(df[col].dtype)
        unique_cnt = df[col].nunique()
        missing_cnt = df[col].isnull().sum()
        summary_lines.append(f"- '{col}' ({dtype}): {unique_cnt} unique values, {missing_cnt} missing values")
        
        # Add quick sample or categories for small unique counts or strings
        if unique_cnt <= 10:
            sample_vals = df[col].dropna().unique().tolist()
            summary_lines.append(f"  Sample categories/values: {sample_vals}")
            
    summary_lines.append("\nFirst 3 rows of data (sample):")
    sample_df = df.head(3).to_string()
    summary_lines.append(sample_df)
    
    return "\n".join(summary_lines)
