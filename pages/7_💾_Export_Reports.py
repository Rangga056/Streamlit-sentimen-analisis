import streamlit as st
import pandas as pd
import pickle
import sys
from pathlib import Path
from datetime import datetime
import io
import zipfile

sys.path.append(str(Path(__file__).parent.parent))

from utils.sentiment_analysis import get_sentiment_distribution

st.set_page_config(page_title="Export & Reports", page_icon="💾", layout="wide")

# Initialize session state variables for this page
if 'df_original' not in st.session_state:
    st.session_state.df_original = None
if 'df_cleaned' not in st.session_state:
    st.session_state.df_cleaned = None
if 'df_sentiment' not in st.session_state:
    st.session_state.df_sentiment = None
if 'trained_models' not in st.session_state:
    st.session_state.trained_models = {}
if 'normalization_dict' not in st.session_state:
    from utils.text_processing import DEFAULT_NORMALIZATION_DICT
    st.session_state.normalization_dict = DEFAULT_NORMALIZATION_DICT.copy()
if 'sentiment_analyzer' not in st.session_state:
    st.session_state.sentiment_analyzer = None
if 'model_type' not in st.session_state:
    st.session_state.model_type = None

st.title("💾 Export & Reports")
st.markdown("Download analysis results, trained models, and comprehensive reports")

# Check what's available
has_data = st.session_state.df_original is not None
has_cleaned = st.session_state.df_cleaned is not None
has_sentiment = st.session_state.df_sentiment is not None
has_models = bool(st.session_state.trained_models)
has_bert = st.session_state.sentiment_analyzer is not None

# Status overview
st.markdown("### 📊 Export Status")

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    if has_data:
        st.success("✓ Original Data")
    else:
        st.error("✗ Original Data")

with col2:
    if has_cleaned:
        st.success("✓ Cleaned Data")
    else:
        st.error("✗ Cleaned Data")

with col3:
    if has_sentiment:
        st.success("✓ Sentiment Results")
    else:
        st.error("✗ Sentiment Results")

with col4:
    if has_models:
        st.success(f"✓ {len(st.session_state.trained_models)} ML Models")
    else:
        st.error("✗ ML Models")

with col5:
    if has_bert:
        st.success("✓ BERT Model")
    else:
        st.error("✗ BERT Model")

st.markdown("---")

# Tabs for different export types
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📥 Data Export", 
    "🤖 ML Models Export", 
    "🧠 BERT Model Export",
    "📦 Complete Package",
    "📄 PDF Report"
])

# TAB 1: DATA EXPORT
with tab1:
    st.markdown("### 📥 Export Data Files")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Original Data")
        if has_data:
            csv_original = st.session_state.df_original.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Original Data",
                data=csv_original,
                file_name=f"original_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.info(f"Rows: {len(st.session_state.df_original)}")
        else:
            st.warning("No original data available")
        
        st.markdown("#### Cleaned Data")
        if has_cleaned:
            csv_cleaned = st.session_state.df_cleaned.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Cleaned Data",
                data=csv_cleaned,
                file_name=f"cleaned_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            st.info(f"Rows: {len(st.session_state.df_cleaned)}")
        else:
            st.warning("No cleaned data available")
    
    with col2:
        st.markdown("#### Sentiment Results")
        if has_sentiment:
            # Full results
            csv_sentiment = st.session_state.df_sentiment.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Full Results",
                data=csv_sentiment,
                file_name=f"sentiment_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )
            
            # Summary only
            summary_cols = ['text_cleaned', 'sentiment_category', 'confidence_level', 'raw_sentiment_score']
            if all(col in st.session_state.df_sentiment.columns for col in summary_cols):
                csv_summary = st.session_state.df_sentiment[summary_cols].to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Summary Only",
                    data=csv_summary,
                    file_name=f"sentiment_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            
            st.info(f"Rows: {len(st.session_state.df_sentiment)}")
        else:
            st.warning("No sentiment results available")
        
        st.markdown("#### Custom Dictionary")
        if st.session_state.normalization_dict:
            dict_text = "\n".join([f"{k}:{v}" for k, v in st.session_state.normalization_dict.items()])
            st.download_button(
                label="📥 Download Normalization Dict",
                data=dict_text,
                file_name="normalization_dictionary.txt",
                mime="text/plain",
                use_container_width=True
            )
            st.info(f"Entries: {len(st.session_state.normalization_dict)}")

# TAB 2: ML MODELS EXPORT
with tab2:
    st.markdown("### 🤖 Export Machine Learning Models")
    
    if not has_models:
        st.warning("⚠️ No trained models available. Train models first in the Model Training page.")
    else:
        st.info(f"Found {len(st.session_state.trained_models)} trained model(s)")
        
        # Export individual models
        st.markdown("#### Individual Model Export")
        
        for model_name, model_data in st.session_state.trained_models.items():
            with st.expander(f"📦 {model_name} Model", expanded=False):
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"**Performance Metrics:**")
                    metrics = model_data['metrics']
                    
                    metric_col1, metric_col2 = st.columns(2)
                    with metric_col1:
                        st.write(f"• Accuracy: {metrics['accuracy']:.4f}")
                        st.write(f"• Precision: {metrics['precision']:.4f}")
                    with metric_col2:
                        st.write(f"• F1 Score: {metrics['f1_macro']:.4f}")
                        st.write(f"• Recall: {metrics['recall']:.4f}")
                    
                    with st.expander("View Best Parameters"):
                        st.json(model_data['best_params'])
                
                with col2:
                    # Export single model
                    model_bytes = io.BytesIO()
                    pickle.dump(model_data, model_bytes)
                    model_bytes.seek(0)
                    
                    st.download_button(
                        label=f"📥 Download {model_name}",
                        data=model_bytes,
                        file_name=f"{model_name.lower()}_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl",
                        mime="application/octet-stream",
                        use_container_width=True,
                        key=f"download_{model_name}"
                    )
                    
                    st.caption("💡 Load with pickle.load()")
        
        st.markdown("---")
        
        # Export all models together
        st.markdown("#### Export All Models (Bundle)")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.info(f"""
            **Bundle includes:**
            - All {len(st.session_state.trained_models)} trained models
            - Model pipelines (vectorizer + classifier)
            - Best hyperparameters
            - Complete metrics and results
            - Ready to import and use
            """)
        
        with col2:
            all_models_bytes = io.BytesIO()
            pickle.dump(st.session_state.trained_models, all_models_bytes)
            all_models_bytes.seek(0)
            
            st.download_button(
                label="📥 Download All Models Bundle",
                data=all_models_bytes,
                file_name=f"all_models_bundle_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl",
                mime="application/octet-stream",
                use_container_width=True,
                type="primary"
            )
            
            st.caption("💡 Import in Model Training page")

# TAB 3: BERT MODEL EXPORT
with tab3:
    st.markdown("### 🧠 Export BERT Model")
    
    if not has_bert:
        st.warning("⚠️ No BERT model loaded. Load a model first in the Sentiment Analysis page.")
    else:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.success(f"✓ BERT Model loaded: {st.session_state.model_type}")
            
            st.markdown("**Model Information:**")
            st.write(f"• Model Type: {st.session_state.model_type}")
            st.write(f"• Status: Ready to export")
            
            st.info("""
            **What's included:**
            - Complete BERT pipeline
            - Tokenizer and model weights
            - Model configuration
            - Ready for immediate use
            
            **Note:** BERT models are large (~500MB)
            """)
        
        with col2:
            if st.button("💾 Prepare BERT Export", use_container_width=True, type="primary"):
                try:
                    with st.spinner("Preparing BERT model for export..."):
                        model_data = {
                            'analyzer': st.session_state.sentiment_analyzer,
                            'model_type': st.session_state.model_type,
                            'export_date': datetime.now().isoformat()
                        }
                        
                        model_bytes = io.BytesIO()
                        pickle.dump(model_data, model_bytes)
                        model_bytes.seek(0)
                        
                        st.download_button(
                            label="📥 Download BERT Model",
                            data=model_bytes,
                            file_name=f"bert_model_{st.session_state.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl",
                            mime="application/octet-stream",
                            use_container_width=True
                        )
                        st.success("✓ Ready to download!")
                
                except Exception as e:
                    st.error(f"Error preparing export: {e}")

# TAB 4: COMPLETE PACKAGE
with tab4:
    st.markdown("### 📦 Export Complete Analysis Package")
    st.markdown("Download everything in one ZIP file for easy backup and sharing")
    
    # Check what's available
    available_items = []
    if has_data:
        available_items.append("Original Data CSV")
    if has_cleaned:
        available_items.append("Cleaned Data CSV")
    if has_sentiment:
        available_items.append("Sentiment Results CSV")
    if has_models:
        available_items.append(f"{len(st.session_state.trained_models)} ML Model(s)")
    if has_bert:
        available_items.append("BERT Model")
    if st.session_state.normalization_dict:
        available_items.append("Normalization Dictionary")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("#### Package Contents")
        
        if available_items:
            st.success(f"✓ {len(available_items)} items ready to export")
            for item in available_items:
                st.write(f"• {item}")
        else:
            st.warning("No items available to export")
        
        st.markdown("---")
        
        # Options
        st.markdown("#### Export Options")
        
        include_data = st.checkbox("Include Data Files (CSV)", value=True)
        include_ml_models = st.checkbox("Include ML Models", value=has_models, disabled=not has_models)
        include_bert = st.checkbox("Include BERT Model", value=False, 
                                   help="BERT models are large (~500MB)")
        include_config = st.checkbox("Include Configuration Files", value=True)
    
    with col2:
        st.markdown("#### Package Info")
        
        estimated_size = 0
        if include_data and has_sentiment:
            estimated_size += 1  # ~1MB for CSV
        if include_ml_models and has_models:
            estimated_size += 50  # ~50MB for ML models
        if include_bert and has_bert:
            estimated_size += 500  # ~500MB for BERT
        if include_config:
            estimated_size += 0.1  # ~100KB for config
        
        st.metric("Estimated Size", f"~{estimated_size:.0f} MB")
        st.metric("Items", len([x for x in [include_data, include_ml_models, include_bert, include_config] if x]))
    
    st.markdown("---")
    
    if st.button("📦 Create Complete Package", type="primary", use_container_width=True):
        if not any([include_data, include_ml_models, include_bert, include_config]):
            st.error("Please select at least one item to export!")
        else:
            try:
                with st.spinner("Creating package..."):
                    # Create ZIP file in memory
                    zip_buffer = io.BytesIO()
                    
                    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                        
                        # Add data files
                        if include_data:
                            if has_data:
                                csv_data = st.session_state.df_original.to_csv(index=False)
                                zip_file.writestr(f"data/original_data_{timestamp}.csv", csv_data)
                            
                            if has_cleaned:
                                csv_cleaned = st.session_state.df_cleaned.to_csv(index=False)
                                zip_file.writestr(f"data/cleaned_data_{timestamp}.csv", csv_cleaned)
                            
                            if has_sentiment:
                                csv_sentiment = st.session_state.df_sentiment.to_csv(index=False)
                                zip_file.writestr(f"data/sentiment_results_{timestamp}.csv", csv_sentiment)
                        
                        # Add ML models
                        if include_ml_models and has_models:
                            # Individual models
                            for model_name, model_data in st.session_state.trained_models.items():
                                model_bytes = pickle.dumps(model_data)
                                zip_file.writestr(f"models/ml/{model_name.lower()}_{timestamp}.pkl", model_bytes)
                            
                            # Bundle
                            bundle_bytes = pickle.dumps(st.session_state.trained_models)
                            zip_file.writestr(f"models/ml/all_models_bundle_{timestamp}.pkl", bundle_bytes)
                        
                        # Add BERT model
                        if include_bert and has_bert:
                            bert_data = {
                                'analyzer': st.session_state.sentiment_analyzer,
                                'model_type': st.session_state.model_type
                            }
                            bert_bytes = pickle.dumps(bert_data)
                            zip_file.writestr(f"models/bert/bert_model_{timestamp}.pkl", bert_bytes)
                        
                        # Add configuration files
                        if include_config:
                            # Normalization dictionary
                            if st.session_state.normalization_dict:
                                dict_text = "\n".join([f"{k}:{v}" for k, v in st.session_state.normalization_dict.items()])
                                zip_file.writestr("config/normalization_dict.txt", dict_text)
                            
                            # Export metadata
                            metadata = {
                                'export_date': datetime.now().isoformat(),
                                'total_samples': len(st.session_state.df_sentiment) if has_sentiment else 0,
                                'models_included': list(st.session_state.trained_models.keys()) if has_models else [],
                                'bert_model': st.session_state.model_type if has_bert else None
                            }
                            zip_file.writestr("config/metadata.json", str(metadata))
                            
                            # README
                            readme_content = f"""
# Sentiment Analysis Export Package
Export Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Contents:
- Data files: {'Yes' if include_data else 'No'}
- ML Models: {'Yes (' + str(len(st.session_state.trained_models)) + ' models)' if include_ml_models else 'No'}
- BERT Model: {'Yes (' + st.session_state.model_type + ')' if include_bert else 'No'}
- Configuration: {'Yes' if include_config else 'No'}

## How to Use:
1. Extract the ZIP file
2. Import models in the Streamlit dashboard:
   - ML Models: Go to Model Training > Import Models tab
   - BERT Model: Go to Sentiment Analysis > Configuration tab
3. Load data files for analysis

## File Structure:
/data/ - CSV data files
/models/ml/ - Machine learning models
/models/bert/ - BERT model files
/config/ - Configuration and dictionary files
                            """
                            zip_file.writestr("README.txt", readme_content)
                    
                    zip_buffer.seek(0)
                    
                    st.download_button(
                        label="📥 Download Complete Package (ZIP)",
                        data=zip_buffer,
                        file_name=f"sentiment_analysis_package_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip",
                        mime="application/zip",
                        use_container_width=True,
                        type="primary"
                    )
                    
                    st.success("✓ Package created successfully!")
            
            except Exception as e:
                st.error(f"Error creating package: {e}")

# TAB 5: PDF REPORT (Continuation from line 394)
with tab5:
    st.markdown("### 📄 Generate PDF Report")
    
    if not has_sentiment:
        st.warning("⚠️ No sentiment results available. Complete sentiment analysis first.")
    else:
        st.markdown("#### Report Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            report_title = st.text_input(
                "Report Title",
                value="MBG Sentiment Analysis Report"
            )
            
            report_author = st.text_input(
                "Author/Organization",
                value="Sentiment Analysis Team"
            )
            
            include_sections = st.multiselect(
                "Include Sections:",
                [
                    "Executive Summary",
                    "Data Overview",
                    "Sentiment Distribution",
                    "Model Performance",
                    "Sample Results",
                    "Methodology"
                ],
                default=[
                    "Executive Summary",
                    "Data Overview",
                    "Sentiment Distribution",
                    "Model Performance"
                ]
            )
        
        with col2:
            st.markdown("#### Report Preview")
            
            dist = get_sentiment_distribution(st.session_state.df_sentiment)
            
            st.info(f"""
            **Report will include:**
            - Title: {report_title}
            - Author: {report_author}
            - Total Samples: {len(st.session_state.df_sentiment)}
            - Negative: {dist.get('negative', {}).get('percentage', 0)}%
            - Neutral: {dist.get('neutral', {}).get('percentage', 0)}%
            - Positive: {dist.get('positive', {}).get('percentage', 0)}%
            - Models Trained: {len(st.session_state.trained_models) if has_models else 0}
            - Sections: {len(include_sections)}
            """)
        
        if st.button("📄 Generate PDF Report", type="primary", use_container_width=True):
            with st.spinner("Generating PDF report..."):
                try:
                    from reportlab.lib.pagesizes import letter, A4
                    from reportlab.lib import colors
                    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
                    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
                    from reportlab.lib.units import inch
                    
                    # Create PDF in memory
                    pdf_buffer = io.BytesIO()
                    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
                    story = []
                    styles = getSampleStyleSheet()
                    
                    # Title
                    title_style = ParagraphStyle(
                        'CustomTitle',
                        parent=styles['Heading1'],
                        fontSize=24,
                        textColor=colors.HexColor('#1f2937'),
                        spaceAfter=30,
                        alignment=1  # Center
                    )
                    story.append(Paragraph(report_title, title_style))
                    story.append(Spacer(1, 0.2*inch))
                    
                    # Metadata
                    story.append(Paragraph(f"<b>Author:</b> {report_author}", styles['Normal']))
                    story.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
                    story.append(Spacer(1, 0.3*inch))
                    
                    # Executive Summary
                    if "Executive Summary" in include_sections:
                        story.append(Paragraph("Executive Summary", styles['Heading2']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        summary_text = f"""
                        This report presents the results of sentiment analysis performed on {len(st.session_state.df_sentiment)} 
                        text samples. The analysis utilized BERT-based models with custom rule-based refinement to classify 
                        sentiments into negative, neutral, and positive categories.
                        <br/><br/>
                        <b>Key Findings:</b><br/>
                        • Negative sentiment: {dist.get('negative', {}).get('count', 0)} samples 
                        ({dist.get('negative', {}).get('percentage', 0)}%)<br/>
                        • Neutral sentiment: {dist.get('neutral', {}).get('count', 0)} samples 
                        ({dist.get('neutral', {}).get('percentage', 0)}%)<br/>
                        • Positive sentiment: {dist.get('positive', {}).get('count', 0)} samples 
                        ({dist.get('positive', {}).get('percentage', 0)}%)<br/>
                        """
                        
                        story.append(Paragraph(summary_text, styles['Normal']))
                        story.append(Spacer(1, 0.3*inch))
                    
                    # Data Overview
                    if "Data Overview" in include_sections:
                        story.append(Paragraph("Data Overview", styles['Heading2']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        # Statistics table
                        data_stats = [
                            ['Metric', 'Value'],
                            ['Total Samples', str(len(st.session_state.df_sentiment))],
                            ['Model Type', st.session_state.model_type if has_bert else 'N/A'],
                            ['Processing Date', datetime.now().strftime('%Y-%m-%d')],
                            ['Avg Confidence', f"{st.session_state.df_sentiment['raw_sentiment_score'].mean():.3f}"]
                        ]
                        
                        t = Table(data_stats, colWidths=[3*inch, 3*inch])
                        t.setStyle(TableStyle([
                            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                            ('FONTSIZE', (0, 0), (-1, 0), 12),
                            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                            ('GRID', (0, 0), (-1, -1), 1, colors.black)
                        ]))
                        story.append(t)
                        story.append(Spacer(1, 0.3*inch))
                    
                    # Sentiment Distribution
                    if "Sentiment Distribution" in include_sections:
                        story.append(Paragraph("Sentiment Distribution", styles['Heading2']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        dist_data = [
                            ['Sentiment', 'Count', 'Percentage'],
                            ['Negative', 
                             str(dist.get('negative', {}).get('count', 0)),
                             f"{dist.get('negative', {}).get('percentage', 0)}%"],
                            ['Neutral', 
                             str(dist.get('neutral', {}).get('count', 0)),
                             f"{dist.get('neutral', {}).get('percentage', 0)}%"],
                            ['Positive', 
                             str(dist.get('positive', {}).get('count', 0)),
                             f"{dist.get('positive', {}).get('percentage', 0)}%"]
                        ]
                        
                        t = Table(dist_data, colWidths=[2*inch, 2*inch, 2*inch])
                        t.setStyle(TableStyle([
                            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                            ('FONTSIZE', (0, 0), (-1, 0), 12),
                            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                            ('GRID', (0, 0), (-1, -1), 1, colors.black)
                        ]))
                        story.append(t)
                        story.append(Spacer(1, 0.3*inch))
                    
                    # Model Performance
                    if "Model Performance" in include_sections and has_models:
                        story.append(Paragraph("Model Performance", styles['Heading2']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        perf_text = f"""
                        A total of {len(st.session_state.trained_models)} machine learning model(s) were trained 
                        for sentiment classification. The following table summarizes their performance:
                        """
                        story.append(Paragraph(perf_text, styles['Normal']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        # Model comparison table
                        model_data = [['Model', 'Accuracy', 'F1 Score', 'Precision', 'Recall']]
                        
                        for model_name, model_result in st.session_state.trained_models.items():
                            metrics = model_result['metrics']
                            model_data.append([
                                model_name,
                                f"{metrics['accuracy']:.4f}",
                                f"{metrics['f1_macro']:.4f}",
                                f"{metrics['precision']:.4f}",
                                f"{metrics['recall']:.4f}"
                            ])
                        
                        t = Table(model_data, colWidths=[1.5*inch, 1.3*inch, 1.3*inch, 1.3*inch, 1.3*inch])
                        t.setStyle(TableStyle([
                            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                            ('FONTSIZE', (0, 0), (-1, 0), 10),
                            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                            ('GRID', (0, 0), (-1, -1), 1, colors.black)
                        ]))
                        story.append(t)
                        story.append(Spacer(1, 0.3*inch))
                    
                    # Sample Results
                    if "Sample Results" in include_sections:
                        story.append(Paragraph("Sample Results", styles['Heading2']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        sample_text = "The following are sample texts with their sentiment classifications:"
                        story.append(Paragraph(sample_text, styles['Normal']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        # Sample data (5 from each category)
                        samples = []
                        for sentiment in ['negative', 'neutral', 'positive']:
                            sentiment_df = st.session_state.df_sentiment[
                                st.session_state.df_sentiment['sentiment_category'] == sentiment
                            ].head(3)
                            
                            for _, row in sentiment_df.iterrows():
                                text = row['text_cleaned'][:100] + '...' if len(row['text_cleaned']) > 100 else row['text_cleaned']
                                samples.append([
                                    text,
                                    sentiment.capitalize(),
                                    row['confidence_level'].capitalize()
                                ])
                        
                        if samples:
                            sample_data = [['Text (truncated)', 'Sentiment', 'Confidence']] + samples
                            
                            t = Table(sample_data, colWidths=[3.5*inch, 1.5*inch, 1.5*inch])
                            t.setStyle(TableStyle([
                                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                                ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
                                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                                ('FONTSIZE', (0, 0), (-1, 0), 10),
                                ('FONTSIZE', (0, 1), (-1, -1), 8),
                                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                                ('GRID', (0, 0), (-1, -1), 1, colors.black),
                                ('VALIGN', (0, 0), (-1, -1), 'TOP')
                            ]))
                            story.append(t)
                        story.append(Spacer(1, 0.3*inch))
                    
                    # Methodology
                    if "Methodology" in include_sections:
                        story.append(PageBreak())
                        story.append(Paragraph("Methodology", styles['Heading2']))
                        story.append(Spacer(1, 0.1*inch))
                        
                        methodology_text = """
                        <b>1. Data Preprocessing:</b><br/>
                        Text data underwent comprehensive preprocessing including cleaning, normalization, 
                        removal of special characters, URLs, and stopwords. Custom dictionaries were applied 
                        for Indonesian slang and informal language normalization.<br/><br/>
                        
                        <b>2. Sentiment Analysis:</b><br/>
                        BERT-based models were employed for initial sentiment prediction. The analysis pipeline 
                        included rule-based refinement using veto words and keyword matching for improved accuracy 
                        in domain-specific contexts.<br/><br/>
                        
                        <b>3. Model Training:</b><br/>
                        Multiple machine learning classifiers were trained using TF-IDF vectorization. 
                        GridSearchCV with cross-validation was used for hyperparameter optimization. 
                        SMOTE was applied to handle class imbalance.<br/><br/>
                        
                        <b>4. Evaluation Metrics:</b><br/>
                        Models were evaluated using accuracy, precision, recall, F1-score, confusion matrices, 
                        and ROC curves. Macro-averaging was used to ensure balanced performance across all sentiment classes.
                        """
                        
                        story.append(Paragraph(methodology_text, styles['Normal']))
                        story.append(Spacer(1, 0.3*inch))
                    
                    # Footer
                    story.append(PageBreak())
                    footer_style = ParagraphStyle(
                        'Footer',
                        parent=styles['Normal'],
                        fontSize=8,
                        textColor=colors.grey,
                        alignment=1
                    )
                    story.append(Paragraph(
                        f"Generated by MBG Sentiment Analysis System | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
                        footer_style
                    ))
                    
                    # Build PDF
                    doc.build(story)
                    pdf_buffer.seek(0)
                    
                    # Download button
                    st.download_button(
                        label="📥 Download PDF Report",
                        data=pdf_buffer,
                        file_name=f"sentiment_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                        type="primary"
                    )
                    
                    st.success("✓ PDF Report generated successfully!")
                    
                except ImportError:
                    st.error("""
                    ⚠️ ReportLab library not installed!
                    
                    Please install it using:
                    ```
                    pip install reportlab
                    ```
                    """)
                    
                except Exception as e:
                    st.error(f"Error generating PDF: {str(e)}")
                    st.info("You can still export data in CSV format from the Data Export tab.")

st.markdown("---")
st.markdown("**💡 Tip:** Use the Complete Package option for a full backup of your analysis")