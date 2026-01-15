import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from src.morphology.features import MorphologyFeatureExtractor
from src.graphology.features import GraphologyFeatureExtractor
from src.video.model import VideoModel
from src.sync.synchronizer import VideoTextSynchronizer
from src.fusion.classifier import FusionClassifier
import shap

st.set_page_config(
    page_title="Детектор лжи по рукописному тексту",
    page_icon="📝",
    layout="wide"
)

st.title("📝 Мультимодальный детектор лжи")
st.markdown("Система анализа рукописного текста, оцифрованного текста и видеозаписи для определения достоверности информации")

if 'classifier' not in st.session_state:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'fusion_model.pkl')
    st.session_state.classifier = FusionClassifier(model_path=model_path)

if st.session_state.classifier.is_trained:
    st.success("Модель классификации загружена и готова к использованию!")
else:
    st.warning("Не удалось загрузить модель")

with st.sidebar:
    st.header("Загрузка данных")
    
    uploaded_image = st.file_uploader(
        "Рукописный текст (изображение)",
        type=['png', 'jpg', 'jpeg']
    )
    
    uploaded_text = st.file_uploader(
        "Оцифрованный текст",
        type=['txt']
    )
    
    text_input = st.text_area(
        "Или введите текст напрямую",
        height=100
    )
    
    uploaded_video = st.file_uploader(
        "Видеозапись процесса написания",
        type=['mp4', 'avi', 'mov']
    )
    
    personality_type = st.selectbox(
        "Тип личности (опционально)",
        ["", "холерик", "сангвиник", "меланхолик", "флегматик"]
    )
    
    analyze_button = st.button("🔍 Запустить анализ", type="primary")

if analyze_button:
    if not uploaded_image:
        st.error("Пожалуйста, загрузите изображение рукописного текста")
    elif not uploaded_text and not text_input:
        st.error("Пожалуйста, загрузите или введите оцифрованный текст")
    elif not uploaded_video:
        st.error("Пожалуйста, загрузите видеозапись")
    else:
        with st.spinner("Обработка данных..."):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            temp_dir = tempfile.mkdtemp()
            
            try:
                status_text.text("Загрузка изображения...")
                progress_bar.progress(10)
                
                image_bytes = uploaded_image.read()
                nparr = np.frombuffer(image_bytes, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                status_text.text("Анализ графологических признаков...")
                progress_bar.progress(20)
                
                graphology_extractor = GraphologyFeatureExtractor()
                graphology_features = graphology_extractor.extract_all_features(image)
                
                status_text.text("Загрузка текста...")
                progress_bar.progress(40)
                
                if uploaded_text:
                    text = uploaded_text.read().decode('utf-8')
                else:
                    text = text_input
                
                status_text.text("Анализ морфологических признаков...")
                progress_bar.progress(50)
                
                morphology_extractor = MorphologyFeatureExtractor()
                morphology_features = morphology_extractor.extract_all_features(text)
                
                status_text.text("Загрузка видео...")
                progress_bar.progress(60)
                
                video_path = os.path.join(temp_dir, "video.mp4")
                with open(video_path, "wb") as f:
                    f.write(uploaded_video.read())
                
                status_text.text("Анализ видеопризнаков...")
                progress_bar.progress(70)
                
                video_model = VideoModel()
                video_features_dict = {}
                try:
                    frames_data = video_model.pose_estimator.process_video(video_path)
                    from src.video.motion import MotionAnalyzer
                    motion_analyzer = MotionAnalyzer()
                    video_features_dict = motion_analyzer.analyze_motion(frames_data)
                except Exception as e:
                    st.warning(f"Ошибка при анализе видео: {e}")
                    video_features_dict = {}
                
                video_model.release()
                
                status_text.text("Объединение признаков и классификация...")
                progress_bar.progress(85)
                
                personality = personality_type if personality_type else None
                fused_features = st.session_state.classifier.fuse_features(
                    morphology_features,
                    graphology_features,
                    video_features_dict,
                    personality
                )
                
                if st.session_state.classifier.is_trained:
                    result = st.session_state.classifier.predict_with_explanation(
                        fused_features,
                        morphology_features,
                        graphology_features,
                        video_features_dict
                    )
                else:
                    result = {
                        'prediction': 0,
                        'confidence': 50.0,
                        'probabilities': {'truth': 0.5, 'lie': 0.5},
                        'module_contributions': {
                            'morphology': 0.33,
                            'graphology': 0.33,
                            'video': 0.34
                        }
                    }
                    st.warning("Модель не обучена. Показаны демонстрационные результаты.")
                
                progress_bar.progress(100)
                status_text.text("Анализ завершен!")
                
                st.success("✅ Анализ выполнен успешно!")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Результат классификации")
                    
                    prediction_text = "Правда" if result['prediction'] == 0 else "Ложь"
                    confidence = result['confidence']
                    
                    color = "green" if result['prediction'] == 0 else "red"
                    st.markdown(
                        f"<h2 style='color: {color};'>{prediction_text}</h2>",
                        unsafe_allow_html=True
                    )
                    
                    st.metric("Уверенность", f"{confidence:.1f}%")
                    
                    st.subheader("Вероятности")
                    prob_truth = result['probabilities']['truth'] * 100
                    prob_lie = result['probabilities']['lie'] * 100
                    
                    st.progress(prob_truth / 100, text=f"Правда: {prob_truth:.1f}%")
                    st.progress(prob_lie / 100, text=f"Ложь: {prob_lie:.1f}%")
                    
                    fig, ax = plt.subplots(figsize=(6, 4))
                    categories = ['Правда', 'Ложь']
                    values = [prob_truth, prob_lie]
                    colors = ['#2ecc71', '#e74c3c']
                    bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
                    ax.set_ylim([0, 100])
                    ax.set_ylabel('Вероятность (%)')
                    ax.set_title('Распределение вероятностей')
                    for bar, val in zip(bars, values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{val:.1f}%', ha='center', va='bottom', fontweight='bold')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                
                with col2:
                    st.subheader("Вклад модулей")
                    
                    contributions = result.get('module_contributions', {})
                    total = sum(contributions.values())
                    
                    if total > 0:
                        for module, value in contributions.items():
                            percentage = (value / total) * 100 if total > 0 else 0
                            st.write(f"**{module.capitalize()}**: {percentage:.1f}%")
                            st.progress(percentage / 100)
                        
                        fig, ax = plt.subplots(figsize=(6, 4))
                        modules = [m.capitalize() for m in contributions.keys()]
                        percentages = [(v / total * 100) if total > 0 else 0 for v in contributions.values()]
                        colors_pie = ['#3498db', '#2ecc71', '#e74c3c']
                        ax.pie(percentages, labels=modules, autopct='%1.1f%%', 
                              colors=colors_pie[:len(modules)], startangle=90)
                        ax.set_title('Вклад модулей в решение')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    else:
                        st.write("Данные недоступны")
                
                st.subheader("Синхронизация видео с текстом")
                
                synchronizer = VideoTextSynchronizer()
                sync_result = synchronizer.synchronize(video_path, text)
                
                st.write(f"Видео длительностью: {sync_result['video_duration']:.2f} секунд")
                st.write(f"Количество предложений: {len(sync_result['sentences'])}")
                
                if st.checkbox("Показать синхронизацию"):
                    for align in sync_result['alignment'][:5]:
                        st.write(f"**Предложение {align['sentence_index'] + 1}:**")
                        st.write(align['sentence'])
                        st.write(f"Время: {align['start_time']:.2f}s - {align['end_time']:.2f}s")
                        st.divider()
                
                if st.session_state.classifier.is_trained:
                    st.subheader("Визуализация важности признаков (SHAP)")
                    
                    try:
                        if st.session_state.classifier.explainer is None:
                            X_sample = st.session_state.classifier.scaler.transform(
                                np.array([fused_features])
                            )
                            st.session_state.classifier.explainer = shap.TreeExplainer(
                                st.session_state.classifier.model
                            )
                        
                        X_sample = st.session_state.classifier.scaler.transform(
                            np.array([fused_features])
                        )
                        shap_values = st.session_state.classifier.explainer.shap_values(X_sample)
                        
                        if isinstance(shap_values, list):
                            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
                        
                        feature_names = st.session_state.classifier.feature_names
                        if not feature_names:
                            feature_names = [f'Feature_{i}' for i in range(len(fused_features))]
                        
                        if len(shap_values.shape) > 1:
                            shap_vals = shap_values[0]
                        else:
                            shap_vals = shap_values
                        
                        top_indices = np.argsort(np.abs(shap_vals))[::-1][:15]
                        
                        fig, ax = plt.subplots(figsize=(10, 8))
                        y_pos = np.arange(len(top_indices))
                        values = shap_vals[top_indices]
                        colors_bar = ['#e74c3c' if v < 0 else '#2ecc71' for v in values]
                        ax.barh(y_pos, values, color=colors_bar, alpha=0.7, edgecolor='black')
                        ax.set_yticks(y_pos)
                        ax.set_yticklabels([feature_names[i] for i in top_indices], fontsize=8)
                        ax.set_xlabel('SHAP Value')
                        ax.set_title('Top 15 Важнейших Признаков (SHAP)')
                        ax.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                    except Exception as e:
                        st.warning(f"Не удалось создать SHAP визуализацию: {e}")
                        import traceback
                        if st.checkbox("Показать детали ошибки"):
                            st.code(traceback.format_exc())
                
                st.subheader("Детализация признаков")
                
                with st.expander("Морфологические признаки"):
                    st.json(morphology_features)
                    if morphology_features:
                        df_morph = pd.DataFrame([morphology_features])
                        fig, ax = plt.subplots(figsize=(10, 6))
                        df_morph.T.plot(kind='bar', ax=ax, legend=False)
                        ax.set_title('Морфологические признаки')
                        ax.set_ylabel('Значение')
                        plt.xticks(rotation=45, ha='right')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                
                with st.expander("Графологические признаки"):
                    st.json(graphology_features)
                    if graphology_features:
                        df_graph = pd.DataFrame([graphology_features])
                        fig, ax = plt.subplots(figsize=(10, 6))
                        df_graph.T.plot(kind='bar', ax=ax, legend=False, color='#3498db')
                        ax.set_title('Графологические признаки')
                        ax.set_ylabel('Значение')
                        plt.xticks(rotation=45, ha='right')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                
                with st.expander("Видеопризнаки"):
                    st.json(video_features_dict)
                    if video_features_dict:
                        df_video = pd.DataFrame([video_features_dict])
                        fig, ax = plt.subplots(figsize=(10, 6))
                        df_video.T.plot(kind='bar', ax=ax, legend=False, color='#e74c3c')
                        ax.set_title('Видеопризнаки')
                        ax.set_ylabel('Значение')
                        plt.xticks(rotation=45, ha='right')
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                
            except Exception as e:
                st.error(f"Ошибка при обработке: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
            finally:
                import shutil
                shutil.rmtree(temp_dir, ignore_errors=True)

else:
    st.info("👈 Загрузите данные в боковой панели и нажмите 'Запустить анализ'")
    
    tab1, tab2 = st.tabs(["Инструкция", "Визуализации обучения"])
    
    with tab1:
        st.markdown("""
        ### Инструкция по использованию:
        
        1. **Загрузите изображение** рукописного текста (JPEG, PNG)
        2. **Загрузите или введите** оцифрованный текст
        3. **Загрузите видеозапись** процесса написания (MP4, AVI, MOV)
        4. **Опционально** выберите тип личности
        5. **Нажмите "Запустить анализ"**
        
        ### Что анализируется:
        
        - **Графология**: наклон букв, размер, нажим, интервалы, ровность строк
        - **Морфология**: части речи, длина предложений, самореференции, тональность
        - **Видео**: микродвижения рук, движения головы/корпуса, паузы, тремор
        """)
    
    with tab2:
        st.subheader("Визуализации результатов обучения")
        
        from src.utils.results_manager import ResultsManager
        rm = ResultsManager()
        runs = rm.get_all_runs()
        
        if not runs:
            st.info("Нет сохраненных запусков обучения. Обучите модель сначала.")
        else:
            run_options = {f"{run['run_id']} ({run['results'].get('timestamp', 'N/A')})": run['run_id'] 
                          for run in runs[:10]}
            selected_run = st.selectbox("Выберите запуск:", list(run_options.keys()))
            
            if selected_run:
                run_id = run_options[selected_run]
                viz_dir = rm.runs_dir / run_id / "visualizations"
                
                if viz_dir.exists() and any(viz_dir.iterdir()):
                    st.success(f"Найдены визуализации для {run_id}")
                    
                    viz_files = {
                        'confusion_matrix.png': 'Матрица ошибок',
                        'roc_curve.png': 'ROC кривая',
                        'feature_importance.png': 'Важность признаков',
                        'metrics_bar.png': 'Метрики обучения',
                        'feature_distributions.png': 'Распределения признаков'
                    }
                    
                    cols = st.columns(2)
                    for idx, (filename, title) in enumerate(viz_files.items()):
                        filepath = viz_dir / filename
                        if filepath.exists():
                            with cols[idx % 2]:
                                st.subheader(title)
                                st.image(str(filepath), use_container_width=True)
                else:
                    st.info(f"Визуализации для {run_id} еще не созданы.")
                    st.info("Запустите: `python analyze_results.py visualize {run_id}`")
                    
                    if st.button("Создать визуализации сейчас"):
                        try:
                            import subprocess
                            result = subprocess.run(
                                [sys.executable, "analyze_results.py", "visualize", run_id],
                                capture_output=True,
                                text=True,
                                cwd=Path(__file__).parent.parent
                            )
                            if result.returncode == 0:
                                st.success("Визуализации созданы! Обновите страницу.")
                                st.code(result.stdout)
                            else:
                                st.error("Ошибка при создании визуализаций:")
                                st.code(result.stderr)
                        except Exception as e:
                            st.error(f"Ошибка: {e}")

