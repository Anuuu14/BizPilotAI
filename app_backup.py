import streamlit as st
import pandas as pd
import plotly.express as px
from google import genai

st.set_page_config(
    page_title="BizPilot AI",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 BizPilot AI")
st.subheader("Your Intelligent Business Decision Copilot")
st.write("Upload business data and let AI help you make smarter decisions.")

# Gemini connection
client = None

try:
    api_key = st.secrets.get("GEMINI_API_KEY", "").strip()

    if api_key:
        client = genai.Client(api_key=api_key)

except Exception as e:
    st.error(f"Gemini initialization failed: {e}")

# File upload
uploaded_file = st.file_uploader(
    "Upload your business dataset",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.header("📊 Business Overview")

        numeric_cols = df.select_dtypes(
            include="number"
        ).columns.tolist()

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Records", len(df))
        col2.metric("Total Columns", len(df.columns))
        col3.metric("Numeric Columns", len(numeric_cols))

        st.subheader("Dataset Preview")
        st.dataframe(df, use_container_width=True)

        # Charts
        if numeric_cols:
            st.subheader("📈 Data Visualization")

            selected_column = st.selectbox(
                "Choose a column to analyse",
                numeric_cols
            )

            chart = px.histogram(
                df,
                x=selected_column,
                title=f"Distribution of {selected_column}"
            )

            st.plotly_chart(
                chart,
                use_container_width=True
            )

            
        # Gemini AI analysis
        st.header("🤖 AI Business Advisor")

        question = st.text_area(
            "Ask a business question",
            placeholder="Example: What are the important patterns in my data?"
        )

        if st.button("Generate AI Insights"):
            if client is None:
                st.error(
                    "Gemini API key not configured. "
                    "Check your secrets.toml file."
                )

            elif not question.strip():
                st.warning("Please enter a question.")

            else:
                with st.spinner("Gemini is analysing your business data..."):
                    try:
                        summary = df.head(100).to_string(
                            index=False
                        )

                        prompt = f"""
                        You are BizPilot AI, a business decision advisor.

                        Analyse the following business dataset.

                        Dataset columns: {list(df.columns)}
                        Total records: {len(df)}
                        Sample data:
                        {summary}

                        User question: {question}

                        Give:
                        1. Important observations
                        2. Business problems or opportunities
                        3. Practical recommendations
                        4. A clear conclusion

                        Do not invent facts or numbers.
                        """

                        response = client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=prompt
                        )

                        st.subheader("BizPilot AI Insights")
                        st.write(response.text)

                    except Exception as e:
                        st.error(f"AI request failed: {e}")

        # Download report
        st.header("📥 Download Report")

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Analysed Data",
            data=csv_data,
            file_name="bizpilot_analysis.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Unable to process the file: {e}")

else:
    st.info(
        "Upload a CSV or Excel business dataset to begin."
    )

    st.subheader("BizPilot AI Features")
    st.write("📊 Business data analysis")
    st.write("📈 Interactive visualisation")
    st.write("🔍 Machine learning anomaly detection")
    st.write("🤖 Gemini-powered business advice")
    st.write("📥 Downloadable analysis report")