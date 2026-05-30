import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import io
import sys
import traceback
import os

# Set page config before importing other custom modules
st.set_page_config(
    page_title="ByteFlow AI | Data Analysis Assistant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- THEME SELECTION & STYLING -----------------
# We put theme selection in the sidebar early so we can apply styles dynamically
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=64)
    st.markdown("### ByteFlow AI")
    st.markdown("Generative AI Data Copilot")
    st.write("---")
    
    st.markdown("### 🎨 Visual Theme")
    theme_choice = st.radio("Choose App Theme", ["Dark Mode", "Light Mode"], index=0, horizontal=True)
    st.write("---")

if theme_choice == "Dark Mode":
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
        
        /* Global font styles */
        html, body, [class*="css"], .stApp {
            font-family: 'Outfit', sans-serif !important;
        }
        
        /* Title styling */
        .app-title {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            background: linear-gradient(135deg, #FF4B4B, #833AB4, #1F85DE);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.8rem;
            margin-bottom: 0.2rem;
            letter-spacing: -0.5px;
        }
        
        .app-subtitle {
            font-size: 1.1rem;
            color: #7c7c7c;
            margin-bottom: 2rem;
            font-weight: 400;
        }
        
        /* Modern card blocks */
        .metric-card {
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 12px;
            padding: 1.25rem;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1);
            backdrop-filter: blur(5px);
            -webkit-backdrop-filter: blur(5px);
            margin-bottom: 1rem;
            transition: transform 0.2s ease, border 0.2s ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            border: 1px solid rgba(255, 75, 75, 0.4);
        }
        .metric-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #888888;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.6rem;
            font-weight: 600;
            color: #f0f2f6;
        }
        
        /* Code execution logs layout */
        .console-header {
            background: #1e1e1e;
            border-top-left-radius: 8px;
            border-top-right-radius: 8px;
            padding: 6px 12px;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 0.85rem;
            font-weight: 600;
            color: #a8a8a8;
            border: 1px solid #333;
            border-bottom: none;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .console-indicator {
            height: 10px;
            width: 10px;
            border-radius: 50%;
            display: inline-block;
        }
        .console-indicator.success { background-color: #28a745; }
        .console-indicator.error { background-color: #dc3545; }
        
        /* Form input styling */
        .stTextInput>div>div>input {
            background-color: rgba(255, 255, 255, 0.03) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 10px !important;
            font-size: 1.1rem !important;
            padding: 12px 16px !important;
            color: #ffffff !important;
            transition: all 0.3s ease !important;
        }
        .stTextInput>div>div>input:focus {
            border-color: #FF4B4B !important;
            box-shadow: 0 0 10px rgba(255, 75, 75, 0.2) !important;
        }
        
        /* Clickable query badge styling */
        .suggestion-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.05);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 20px;
            padding: 6px 14px;
            margin: 4px;
            font-size: 0.85rem;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        .suggestion-badge:hover {
            background: rgba(255, 75, 75, 0.1);
            border-color: rgba(255, 75, 75, 0.3);
            transform: translateY(-1px);
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Set up matplotlib style for Dark theme
    plt.style.use('dark_background')
    sns.set_theme(style="darkgrid", palette="muted")
    plt.rcParams.update({
        'figure.facecolor': '#0e1117',
        'axes.facecolor': '#161b22',
        'font.family': 'sans-serif',
        'grid.color': '#21262d',
        'text.color': '#c9d1d9',
        'axes.labelcolor': '#c9d1d9',
        'xtick.color': '#8b949e',
        'ytick.color': '#8b949e'
    })
else:
    # Beautiful premium LIGHT theme styles
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
        
        /* Global font styles */
        html, body, [class*="css"], .stApp {
            font-family: 'Outfit', sans-serif !important;
            background-color: #f8f9fa !important;
            color: #1f2937 !important;
        }
        
        /* Title styling */
        .app-title {
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            background: linear-gradient(135deg, #FF4B4B, #E52D27, #B31217);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.8rem;
            margin-bottom: 0.2rem;
            letter-spacing: -0.5px;
        }
        
        .app-subtitle {
            font-size: 1.1rem;
            color: #4b5563;
            margin-bottom: 2rem;
            font-weight: 400;
        }
        
        /* Modern card blocks */
        .metric-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 12px;
            padding: 1.25rem;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
            margin-bottom: 1rem;
            transition: transform 0.2s ease, border 0.2s ease;
        }
        .metric-card:hover {
            transform: translateY(-2px);
            border: 1px solid rgba(255, 75, 75, 0.5);
        }
        .metric-title {
            font-size: 0.85rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #6b7280;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.6rem;
            font-weight: 600;
            color: #111827;
        }
        
        /* Code execution logs layout */
        .console-header {
            background: #f3f4f6;
            border-top-left-radius: 8px;
            border-top-right-radius: 8px;
            padding: 6px 12px;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 0.85rem;
            font-weight: 600;
            color: #374151;
            border: 1px solid #d1d5db;
            border-bottom: none;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .console-indicator {
            height: 10px;
            width: 10px;
            border-radius: 50%;
            display: inline-block;
        }
        .console-indicator.success { background-color: #10b981; }
        .console-indicator.error { background-color: #ef4444; }
        
        /* Form input styling */
        .stTextInput>div>div>input {
            background-color: #ffffff !important;
            border: 1px solid #d1d5db !important;
            border-radius: 10px !important;
            font-size: 1.1rem !important;
            padding: 12px 16px !important;
            color: #111827 !important;
            transition: all 0.3s ease !important;
        }
        .stTextInput>div>div>input:focus {
            border-color: #FF4B4B !important;
            box-shadow: 0 0 10px rgba(255, 75, 75, 0.15) !important;
        }
        
        /* Clickable query badge styling */
        .suggestion-badge {
            display: inline-block;
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 20px;
            padding: 6px 14px;
            margin: 4px;
            font-size: 0.85rem;
            color: #374151;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        .suggestion-badge:hover {
            background: rgba(255, 75, 75, 0.08);
            border-color: rgba(255, 75, 75, 0.4);
            transform: translateY(-1px);
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Set up matplotlib style for Light theme
    plt.style.use('default')
    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({
        'figure.facecolor': '#ffffff',
        'axes.facecolor': '#f9fafb',
        'font.family': 'sans-serif',
        'grid.color': '#e5e7eb',
        'text.color': '#111827',
        'axes.labelcolor': '#111827',
        'xtick.color': '#4b5563',
        'ytick.color': '#4b5563'
    })

from data_profiler import profile_dataframe
from llm_handler import generate_pandas_code

# Make sure directory is ready
os.makedirs("scratch", exist_ok=True)

# ----------------- SESSION STATE -----------------
if "query" not in st.session_state:
    st.session_state.query = ""
if "uploaded_file" not in st.session_state:
    st.session_state.uploaded_file = None

def set_query(q):
    st.session_state.query = q

# ----------------- SIDEBAR: UPLOADER & PROFILER -----------------
with st.sidebar:
    # File Uploader
    uploaded_file = st.file_uploader(
        "Upload dataset (CSV)", 
        type=["csv"],
        help="Upload any standard comma-separated value file to begin analysis."
    )
    
    if uploaded_file is not None:
        st.session_state.uploaded_file = uploaded_file
        
        # Load DataFrame
        @st.cache_data
        def load_csv(file):
            return pd.read_csv(file)
            
        try:
            df = load_csv(uploaded_file)
            st.success("File uploaded successfully!")
            
            # Extract statistics & profile
            profile = profile_dataframe(df)
            
            st.markdown("### 📊 Dataset Profiling")
            
            # Custom styled summary grid
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Rows</div>
                    <div class="metric-value">{profile['rows']:,}</div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Memory</div>
                    <div class="metric-value">{profile['memory_usage_mb']} MB</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Columns</div>
                    <div class="metric-value">{profile['cols']}</div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Missing %</div>
                    <div class="metric-value">{profile['missing_percentage']}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown(f"""
            <div class="metric-card" style="margin-top:-0.5rem;">
                <div class="metric-title">Duplicate Rows</div>
                <div class="metric-value">{profile['duplicates_count']}</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Expander for columns and summaries
            with st.expander("🔍 Column Details & Data Types"):
                st.dataframe(profile["columns_summary"], use_container_width=True)
                
            if profile["numerical_summary"] is not None:
                with st.expander("📈 Numerical Summary Statistics"):
                    st.dataframe(profile["numerical_summary"], use_container_width=True)
                    
            if profile["categorical_summary"] is not None:
                with st.expander("🗂️ Categorical Summary"):
                    st.dataframe(profile["categorical_summary"], use_container_width=True)
            
        except Exception as e:
            st.error(f"Error reading CSV: {e}")
            df = None
    else:
        df = None
        st.info("Upload a CSV file in this panel to enable the Profiler & Query Sandbox.")

# ----------------- MAIN LAYOUT -----------------
st.markdown('<div class="app-title">📊 ByteFlow AI Data Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="app-subtitle">Powered by Google Gemini 2.5 & Pandas Copilot</div>', unsafe_allow_html=True)

if df is not None:
    # 1. Dataset Preview Expandable Card
    with st.expander("📋 Active Dataset Preview (First 5 Rows)", expanded=True):
        st.dataframe(df.head(5), use_container_width=True)
        
    # 2. Main Query Interface
    st.markdown("### 💬 Ask anything about your data")
    st.markdown(
        "*Ask questions in plain English. Gemini will generate and securely execute the necessary Pandas code locally.*"
    )
    
    # Suggested Questions based on uploaded data columns
    st.markdown("**💡 Suggestions & Templates:**")
    
    # Dynamic suggestion logic based on columns
    cols_preview = df.columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    
    suggestions = [
        "Describe the dataset overall",
        "Check for missing values in all columns"
    ]
    if num_cols:
        suggestions.append(f"Find the average and maximum of {num_cols[0]}")
    if cat_cols and num_cols:
        suggestions.append(f"Group by {cat_cols[0]} and compute total {num_cols[0]}")
        suggestions.append(f"Plot a bar chart showing top 10 {cat_cols[0]} by {num_cols[0]}")
    elif len(num_cols) >= 2:
        suggestions.append(f"Plot a scatter plot showing {num_cols[0]} versus {num_cols[1]}")
        
    cols = st.columns(len(suggestions))
    for i, sugg in enumerate(suggestions):
        with cols[i]:
            if st.button(sugg, key=f"sugg_{i}", use_container_width=True):
                st.session_state.query = sugg
                
    # Direct search input
    user_query = st.text_input(
        "Enter your question here...",
        value=st.session_state.query,
        key="query_input",
        placeholder="e.g., Which region has the highest average margin, and plot a bar chart of top 5?"
    )
    
    # Check if user entered something or clicked suggestion
    if user_query:
        st.write("---")
        with st.spinner("🧠 Gemini is reasoning and constructing python script..."):
            try:
                # 3. LLM Code Generation
                generated_code = generate_pandas_code(user_query, df)
                
                # Render code inside clean expnder
                with st.expander("🛠️ Generated Pandas Code", expanded=False):
                    st.code(generated_code, language="python")
                    
                # 4. Safe Local Execution Sandbox
                st.markdown("### ⚡ Execution Results")
                
                # Execution details
                stdout_capture = io.StringIO()
                sys.stdout = stdout_capture
                
                # Expose restricted libraries and variables inside execution scope
                local_scope = {
                    'df': df,
                    'pd': pd,
                    'np': np,
                    'plt': plt,
                    'sns': sns,
                    'result': None,
                    'fig': None
                }
                
                exec_error = None
                try:
                    # Clean plots
                    plt.clf()
                    plt.close('all')
                    
                    # Execute generated Pandas code
                    exec(generated_code, {}, local_scope)
                except Exception as e:
                    exec_error = traceback.format_exc()
                finally:
                    # Reset stdout
                    sys.stdout = sys.__stdout__
                    
                captured_stdout = stdout_capture.getvalue()
                
                # UI Console layout for execution details
                if exec_error:
                    st.markdown("""
                        <div class="console-header">
                            <span class="console-indicator error"></span> Execution Console [ERROR]
                        </div>
                    """, unsafe_allow_html=True)
                    st.error("Execution encountered an error:")
                    st.code(exec_error, language="python")
                else:
                    st.markdown("""
                        <div class="console-header">
                            <span class="console-indicator success"></span> Execution Console [SUCCESS]
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # RENDER OUTPUTS
                    
                    # A. Standard Outputs (print calls)
                    if captured_stdout:
                        st.info("Console Outputs:")
                        st.text(captured_stdout)
                        
                    # B. Result Variable rendering
                    result = local_scope.get('result')
                    if result is not None:
                        st.markdown("**Analyzed Output Data:**")
                        if isinstance(result, (pd.DataFrame, pd.Series)):
                            st.dataframe(result, use_container_width=True)
                        elif isinstance(result, (int, float, str, np.number, np.bool_)):
                            st.metric(label="Result Value", value=str(result))
                        else:
                            st.write(result)
                            
                    # C. Plot/Graph rendering
                    fig = local_scope.get('fig')
                    if fig is None:
                        # Fallback check for any active matplotlib figures if user did not assign to fig variable
                        if plt.get_fignums():
                            fig = plt.gcf()
                            
                    if fig is not None:
                        st.markdown("**Generated Visualization:**")
                        st.pyplot(fig)
                        
            except ValueError as val_err:
                st.warning(str(val_err))
            except PermissionError as perm_err:
                st.error(str(perm_err))
            except Exception as ex:
                st.error(f"Failed to compile or execute: {ex}")
                st.code(traceback.format_exc(), language="python")

else:
    # Beautiful welcome page state - using neutral card backgrounds for light/dark theme compatibility
    st.markdown(f"""
    <div style="text-align: center; padding: 3rem 1.5rem; background: {"rgba(255, 255, 255, 0.02)" if theme_choice == "Dark Mode" else "rgba(0, 0, 0, 0.02)"}; border-radius: 16px; border: 1px dashed {"rgba(255, 255, 255, 0.1)" if theme_choice == "Dark Mode" else "rgba(0, 0, 0, 0.1)"};">
        <img src="https://img.icons8.com/nolan/96/database.png" style="margin-bottom: 1.5rem;" />
        <h2 style="color: {"#ffffff" if theme_choice == "Dark Mode" else "#111827"};">Welcome to the ByteFlow AI Data Copilot</h2>
        <p style="color: {"#888888" if theme_choice == "Dark Mode" else "#4b5563"}; font-size: 1.1rem; max-width: 600px; margin: 0 auto 2rem auto;">
            Auto-profile columns, examine data shapes, analyze distributions, and query metrics in real-time.
            Upload a CSV in the sidebar to kickstart your analysis workspace!
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### ✨ App Capabilities & Security Features")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card" style="height: 100%;">
            <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">📊</div>
            <div class="metric-value" style="font-size: 1.1rem; margin-bottom: 0.5rem;">Automated Profiling</div>
            <p style="font-size: 0.85rem; color:#888;">Generates row/column shapes, data type catalogs, duplicates indices, and distribution summaries automatically.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown(f"""
        <div class="metric-card" style="height: 100%;">
            <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🤖</div>
            <div class="metric-value" style="font-size: 1.1rem; margin-bottom: 0.5rem;">Gemini-Powered Logic</div>
            <p style="font-size: 0.85rem; color:#888;">Utilizes high-context schema mapping & precise instructions inside <b>gemini-2.5-flash</b> to compile plain English into optimized Pandas scripts.</p>
        </div>
        """, unsafe_allow_html=True)
        
    with col3:
        st.markdown(f"""
        <div class="metric-card" style="height: 100%;">
            <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🛡️</div>
            <div class="metric-value" style="font-size: 1.1rem; margin-bottom: 0.5rem;">Secure Sandboxed execution</div>
            <p style="font-size: 0.85rem; color:#888;">Validates code against dangerous imports, filters execution space, intercepts exceptions, and captures prints or figures dynamically.</p>
        </div>
        """, unsafe_allow_html=True)
