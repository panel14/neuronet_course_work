import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))

from src.utils.results_manager import ResultsManager
from src.fusion.classifier import FusionClassifier
import pandas as pd
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
import os


def show_runs():
    rm = ResultsManager()
    runs = rm.get_all_runs()
    
    if not runs:
        print("No runs found.")
        return
    
    print("\n" + "=" * 60)
    print("TRAINING RUNS")
    print("=" * 60)
    
    for run in runs:
        run_id = run['run_id']
        results = run['results']
        
        print(f"\n[{run_id}]")
        print(f"  Timestamp: {results.get('timestamp', 'N/A')}")
        print(f"  Samples: {results.get('num_samples', 'N/A')}")
        
        metrics = results.get('metrics', {})
        if metrics:
            print("  Metrics:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    print(f"    {key}: {value:.4f}")
                else:
                    print(f"    {key}: {value}")


def show_cached_features():
    rm = ResultsManager()
    
    print("\n" + "=" * 60)
    print("CACHED FEATURES")
    print("=" * 60)
    
    cache = rm.cache
    if not cache:
        print("No cached features.")
        return
    
    for sample_id, info in cache.items():
        print(f"\n[{sample_id}]")
        print(f"  Cached: {info.get('timestamp', 'N/A')}")


def export_features():
    rm = ResultsManager()
    output = rm.export_features_to_csv()
    
    if output:
        print(f"\nFeatures exported to: {output}")
        
        df = pd.read_csv(output)
        print(f"\nShape: {df.shape}")
        print(f"Columns: {list(df.columns)[:10]}...")
    else:
        print("No features to export.")


def show_feature_stats():
    rm = ResultsManager()
    output = rm.export_features_to_csv()
    
    if not output:
        print("No features found.")
        return
    
    df = pd.read_csv(output)
    
    print("\n" + "=" * 60)
    print("FEATURE STATISTICS")
    print("=" * 60)
    
    feat_cols = [c for c in df.columns if c.startswith('feat_')]
    
    if feat_cols:
        print(f"\nTotal features: {len(feat_cols)}")
        print(f"Total samples: {len(df)}")
        
        print("\nFeature summary:")
        stats = df[feat_cols].describe().T
        print(stats[['mean', 'std', 'min', 'max']].to_string())


def clear_cache():
    rm = ResultsManager()
    rm.clear_cache()
    print("Cache cleared.")


def _get_readable_feature_name(feature_name: str) -> str:
    translations = {
        'avg_slant': 'Средний наклон букв',
        'slant_std': 'Стд. отклонение наклона',
        'avg_char_height': 'Средняя высота букв',
        'char_height_std': 'Стд. отклонение высоты',
        'avg_char_width': 'Средняя ширина букв',
        'char_width_std': 'Стд. отклонение ширины',
        'pressure_intensity': 'Интенсивность нажима',
        'pressure_variance': 'Вариативность нажима',
        'avg_letter_spacing': 'Средний интервал между буквами',
        'avg_word_spacing': 'Средний интервал между словами',
        'line_straightness': 'Ровность строк',
        'line_straightness_std': 'Стд. отклонение ровности',
        'connectivity_ratio': 'Коэффициент связности',
        'noun_ratio': 'Доля существительных',
        'verb_ratio': 'Доля глаголов',
        'adj_ratio': 'Доля прилагательных',
        'pronoun_ratio': 'Доля местоимений',
        'adverb_ratio': 'Доля наречий',
        'avg_sentence_length': 'Средняя длина предложения',
        'sentence_length_std': 'Стд. отклонение длины',
        'num_sentences': 'Количество предложений',
        'self_reference_ratio': 'Доля самореференций',
        'uncertainty_ratio': 'Доля неопределенности',
        'negation_ratio': 'Доля отрицаний',
        'sentiment_positive': 'Позитивная тональность',
        'sentiment_negative': 'Негативная тональность',
        'sentiment_neutral': 'Нейтральная тональность',
        'repetition_ratio': 'Доля повторений',
        'avg_word_length': 'Средняя длина слова',
        'lexical_diversity': 'Лексическое разнообразие',
        'hand_speed_mean': 'Средняя скорость руки',
        'hand_speed_std': 'Стд. отклонение скорости',
        'hand_tremor': 'Тремор руки',
        'hand_pause_count': 'Количество пауз руки',
        'head_movement_amplitude': 'Амплитуда движений головы',
        'head_movement_frequency': 'Частота движений головы',
        'body_sway': 'Раскачивание корпуса',
        'pause_duration_mean': 'Средняя длительность пауз',
        'pause_frequency': 'Частота пауз',
        'overall_dynamics': 'Общая динамика',
        'posture_change_frequency': 'Частота смены позы',
        'personality_choleric': 'Тип: холерик',
        'personality_sanguine': 'Тип: сангвиник',
        'personality_melancholic': 'Тип: меланхолик',
        'personality_phlegmatic': 'Тип: флегматик'
    }
    
    return translations.get(feature_name, feature_name.replace('_', ' ').title())


def visualize_run_results(run_id: str = None):
    rm = ResultsManager()
    
    if run_id is None:
        runs = rm.get_all_runs()
        if not runs:
            print("No runs found.")
            return
        print("\nAvailable runs:")
        for i, run in enumerate(runs):
            print(f"  {i+1}. {run['run_id']}")
        choice = input("\nSelect run number (or press Enter for latest): ").strip()
        if choice:
            try:
                run_id = runs[int(choice) - 1]['run_id']
            except (ValueError, IndexError):
                print("Invalid selection.")
                return
        else:
            run_id = runs[0]['run_id']
    
    training_data = rm.load_training_data(run_id)
    if not training_data:
        print(f"No training data found for run {run_id}")
        return
    
    results_file = rm.runs_dir / run_id / "results.json"
    if not results_file.exists():
        print(f"No results found for run {run_id}")
        return
    
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    metrics = results.get('metrics', {})
    status = metrics.get('status')
    
    if status == 'insufficient_classes':
        unique_labels = metrics.get('unique_labels', 'N/A')
        samples = metrics.get('samples', 'N/A')
        print(f"Run {run_id} did not train successfully: insufficient classes.")
        print(f"  Found {unique_labels} unique label(s) from {samples} sample(s).")
        print(f"  Need at least 2 classes for binary classification.")
        return
    
    model_path = results.get('model_path', 'data/models/fusion_model.pkl')
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return
    
    classifier = FusionClassifier(model_path=model_path)
    if not classifier.is_trained:
        print(f"Model is not trained for run {run_id}.")
        if status:
            print(f"  Status: {status}")
        return
    
    feature_vectors = [np.array(fv) for fv in training_data['feature_vectors']]
    labels = np.array(training_data['labels'])
    
    X = np.array(feature_vectors)
    X_scaled = classifier.scaler.transform(X)
    y_pred = classifier.model.predict(X_scaled)
    y_proba = classifier.model.predict_proba(X_scaled)[:, 1]
    
    output_dir = rm.runs_dir / run_id / "visualizations"
    output_dir.mkdir(exist_ok=True)
    
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except:
        try:
            plt.style.use('seaborn-darkgrid')
        except:
            plt.style.use('default')
    sns.set_palette("husl")
    
    print(f"\nGenerating visualizations for run {run_id}...")
    
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(labels, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Правда', 'Ложь'],
                yticklabels=['Правда', 'Ложь'])
    ax.set_xlabel('Предсказание')
    ax.set_ylabel('Реальность')
    ax.set_title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Saved: confusion_matrix.png")
    
    if len(np.unique(labels)) == 2:
        fpr, tpr, _ = roc_curve(labels, y_proba)
        roc_auc = auc(fpr, tpr)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curve')
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / 'roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: roc_curve.png (AUC = {roc_auc:.4f})")
    
    if hasattr(classifier.model, 'feature_importances_'):
        importances = classifier.model.feature_importances_
        feature_names = classifier.feature_names if classifier.feature_names else [f'Feature_{i}' for i in range(len(importances))]
        
        readable_names = [_get_readable_feature_name(name) for name in feature_names]
        
        indices = np.argsort(importances)[::-1][:20]
        
        fig, ax = plt.subplots(figsize=(12, 10))
        bars = ax.barh(range(len(indices)), importances[indices], align='center', color='steelblue')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([readable_names[i] for i in indices], fontsize=9)
        ax.set_xlabel('Важность признака', fontsize=11, fontweight='bold')
        ax.set_title('Топ-20 важных признаков', fontsize=13, fontweight='bold', pad=20)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        
        for i, (bar, val) in enumerate(zip(bars, importances[indices])):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f' {val:.4f}', ha='left', va='center', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: feature_importance.png")
    
    metrics = results.get('metrics', {})
    if metrics:
        metric_names = ['train_accuracy', 'train_precision', 'train_recall', 'train_f1']
        metric_values = [metrics.get(m, 0) for m in metric_names]
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(metric_labels, metric_values, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
        ax.set_ylim([0, 1])
        ax.set_ylabel('Score')
        ax.set_title('Training Metrics')
        for bar, val in zip(bars, metric_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}', ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig(output_dir / 'metrics_bar.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: metrics_bar.png")
    
    if len(feature_vectors) > 0:
        df_features = pd.DataFrame(feature_vectors)
        feat_cols = df_features.columns[:10]
        
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()
        
        for i, col in enumerate(feat_cols):
            if i < len(axes):
                axes[i].hist(df_features[col], bins=20, edgecolor='black', alpha=0.7)
                axes[i].set_title(f'Feature {col}', fontsize=8)
                axes[i].set_xlabel('Value', fontsize=7)
                axes[i].set_ylabel('Frequency', fontsize=7)
        
        plt.tight_layout()
        plt.savefig(output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  ✓ Saved: feature_distributions.png")
    
    print(f"\nAll visualizations saved to: {output_dir}")


def visualize_all_runs():
    rm = ResultsManager()
    runs = rm.get_all_runs()
    
    if not runs:
        print("No runs found.")
        return
    
    print(f"\nFound {len(runs)} run(s). Generating visualizations for all...")
    for run in runs:
        try:
            visualize_run_results(run['run_id'])
        except Exception as e:
            print(f"Error visualizing run {run['run_id']}: {e}")
            import traceback
            traceback.print_exc()


def main():
    print("\nBelay - Results Analysis")
    print("-" * 30)
    print("1. Show training runs")
    print("2. Show cached features")
    print("3. Export features to CSV")
    print("4. Show feature statistics")
    print("5. Visualize run results")
    print("6. Visualize all runs")
    print("7. Clear cache")
    print("0. Exit")
    print("-" * 30)
    
    choice = input("Select option: ").strip()
    
    if choice == "1":
        show_runs()
    elif choice == "2":
        show_cached_features()
    elif choice == "3":
        export_features()
    elif choice == "4":
        show_feature_stats()
    elif choice == "5":
        visualize_run_results()
    elif choice == "6":
        visualize_all_runs()
    elif choice == "7":
        confirm = input("Are you sure? (y/n): ").strip().lower()
        if confirm == 'y':
            clear_cache()
    elif choice == "0":
        print("Bye!")
    else:
        print("Invalid option")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        cmd = sys.argv[1]
        if cmd == "runs":
            show_runs()
        elif cmd == "cache":
            show_cached_features()
        elif cmd == "export":
            export_features()
        elif cmd == "stats":
            show_feature_stats()
        elif cmd == "visualize" or cmd == "viz":
            if len(sys.argv) > 2:
                visualize_run_results(sys.argv[2])
            else:
                visualize_run_results()
        elif cmd == "visualize-all" or cmd == "viz-all":
            visualize_all_runs()
        elif cmd == "clear":
            clear_cache()
        else:
            print(f"Unknown command: {cmd}")
            print("Usage: python analyze_results.py [runs|cache|export|stats|visualize|visualize-all|clear]")
    else:
        main()
