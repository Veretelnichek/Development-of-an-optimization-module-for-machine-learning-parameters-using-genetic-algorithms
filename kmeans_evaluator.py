import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class KMeansEvaluator:
    def __init__(self, app):
        self.app = app
        self.best_train_score = -1
        self.best_test_score = -1
        self.best_train_params = None
        self.best_test_params = None
        self.best_train_individual = None
        self.best_test_individual = None
        self.ga_running = False

    def decode_individual(self, individual):
        """Декодирование особи в параметры K-means"""
        n_clusters = int(individual[0])
        init_method = 'k-means++' if individual[1] == 0 else 'random'
        max_iter = int(individual[2])
        n_init = int(individual[3])
        tol = float(individual[4])

        return {
            'n_clusters': n_clusters,
            'init': init_method,
            'max_iter': max_iter,
            'n_init': n_init,
            'tol': tol
        }

    def evaluate_kmeans(self, individual, X_train, X_test, gen_num, ind_num, total_inds):
        """Оценка качества K-means и логирование информации по особи"""
        try:
            params = self.decode_individual(individual)

            # Проверка валидности параметров
            if params['n_clusters'] < 2 or params['n_clusters'] > len(X_train):
                return -1.0  # Возвращаем просто число, а не кортеж

            if params['max_iter'] < 1 or params['n_init'] < 1:
                return -1.0  # Возвращаем просто число, а не кортеж

            # Обучение K-means
            kmeans = KMeans(
                n_clusters=params['n_clusters'],
                init=params['init'],
                max_iter=params['max_iter'],
                n_init=params['n_init'],
                tol=params['tol'],
                random_state=42
            )

            # Кластеризация на обучающей и тестовой выборках
            train_labels = kmeans.fit_predict(X_train)
            test_labels = kmeans.predict(X_test)

            # Проверка качества кластеризации
            unique_train = len(np.unique(train_labels))
            if unique_train < 2:
                return -1.0  # Возвращаем просто число, а не кортеж

            # Оценка качества через silhouette score
            train_score = silhouette_score(X_train, train_labels)
            test_score = silhouette_score(X_test, test_labels)

            # Логирование информации по особи
            log_message = f"\n=== ОСОБЬ {ind_num + 1}/{total_inds} (Поколение {gen_num + 1}) ===\n"
            log_message += f"Параметры:\n"
            log_message += f"  n_clusters: {params['n_clusters']}\n"
            log_message += f"  init: {params['init']}\n"
            log_message += f"  max_iter: {params['max_iter']}\n"
            log_message += f"  n_init: {params['n_init']}\n"
            log_message += f"  tol: {params['tol']:.6f}\n"
            log_message += f"Результаты:\n"
            log_message += f"  Silhouette (train): {train_score:.4f}\n"
            log_message += f"  Silhouette (test): {test_score:.4f}\n"
            log_message += f"  Инерция: {kmeans.inertia_:.2f}\n"
            log_message += f"  Итераций выполнено: {kmeans.n_iter_}\n"

            self.app.root.after(0, lambda: self.app.kmeans_log(log_message))

            # Обновление лучших параметров по обучению
            if train_score > self.best_train_score:
                self.best_train_score = train_score
                self.best_train_params = params.copy()
                self.best_train_individual = individual.copy()
                self.update_best_params_display()

            # Обновление лучших параметров по тестированию
            if test_score > self.best_test_score:
                self.best_test_score = test_score
                self.best_test_params = params.copy()
                self.best_test_individual = individual.copy()
                self.update_best_params_display()

            # Обновление графиков для текущей особи
            if ind_num == 0:  # Обновляем для первой особи в поколении
                self.plot_current_clustering(X_train, X_test, train_labels, test_labels, params, "Текущая особь")

            return train_score  # Возвращаем просто число, а не кортеж

        except Exception as e:
            error_msg = f"\nОСОБЬ {ind_num + 1}: Ошибка - {str(e)}\n"
            self.app.root.after(0, lambda: self.app.kmeans_log(error_msg))
            return -1.0  # Возвращаем просто число, а не кортеж

    def plot_current_clustering(self, X_train, X_test, train_labels, test_labels, params, title):
        """Построение графиков для текущей особи"""
        try:
            # Очистка фрейма текущей особи
            for widget in self.app.kmeans_current_frame.winfo_children():
                widget.destroy()

            # Создание subplots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

            # График для обучающей выборки
            scatter1 = ax1.scatter(X_train[:, 0], X_train[:, 1], c=train_labels,
                                   cmap='viridis', s=30, alpha=0.8)
            ax1.set_title(
                f'{title} - Обучающая\nk={params["n_clusters"]}, score={silhouette_score(X_train, train_labels):.3f}')
            ax1.set_xlabel('Feature 1')
            ax1.set_ylabel('Feature 2')
            plt.colorbar(scatter1, ax=ax1)

            # График для тестовой выборки
            scatter2 = ax2.scatter(X_test[:, 0], X_test[:, 1], c=test_labels,
                                   cmap='viridis', s=30, alpha=0.8)
            ax2.set_title(
                f'{title} - Тестовая\nk={params["n_clusters"]}, score={silhouette_score(X_test, test_labels):.3f}')
            ax2.set_xlabel('Feature 1')
            ax2.set_ylabel('Feature 2')
            plt.colorbar(scatter2, ax=ax2)

            plt.tight_layout()

            # Встраивание в интерфейс
            canvas = FigureCanvasTkAgg(fig, master=self.app.kmeans_current_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as e:
            error_msg = f"Ошибка при построении графиков: {str(e)}\n"
            self.app.root.after(0, lambda: self.app.kmeans_log(error_msg))

    def plot_best_clustering(self, X_train, X_test, best_train_individual, best_test_individual):
        """Построение графиков для лучших особей"""
        try:
            # Очистка фрейма лучших особей
            for widget in self.app.kmeans_best_frame.winfo_children():
                widget.destroy()

            if best_train_individual is None or best_test_individual is None:
                return

            # Параметры лучших особей
            train_params = self.decode_individual(best_train_individual)
            test_params = self.decode_individual(best_test_individual)

            # Обучение моделей для лучших особей
            kmeans_train = KMeans(**train_params, random_state=42)
            kmeans_test = KMeans(**test_params, random_state=42)

            train_labels_train = kmeans_train.fit_predict(X_train)
            test_labels_train = kmeans_train.predict(X_test)

            train_labels_test = kmeans_test.fit_predict(X_train)
            test_labels_test = kmeans_test.predict(X_test)

            # Создание subplots
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

            # Лучшая по обучению - обучающая выборка
            scatter1 = ax1.scatter(X_train[:, 0], X_train[:, 1], c=train_labels_train,
                                   cmap='viridis', s=30, alpha=0.8)
            ax1.set_title(
                f'Лучшая по обучению - Обучающая\nk={train_params["n_clusters"]}, score={self.best_train_score:.3f}')
            ax1.set_xlabel('Feature 1')
            ax1.set_ylabel('Feature 2')
            plt.colorbar(scatter1, ax=ax1)

            # Лучшая по обучению - тестовая выборка
            scatter2 = ax2.scatter(X_test[:, 0], X_test[:, 1], c=test_labels_train,
                                   cmap='viridis', s=30, alpha=0.8)
            ax2.set_title(
                f'Лучшая по обучению - Тестовая\nk={train_params["n_clusters"]}, score={silhouette_score(X_test, test_labels_train):.3f}')
            ax2.set_xlabel('Feature 1')
            ax2.set_ylabel('Feature 2')
            plt.colorbar(scatter2, ax=ax2)

            # Лучшая по тестированию - обучающая выборка
            scatter3 = ax3.scatter(X_train[:, 0], X_train[:, 1], c=train_labels_test,
                                   cmap='viridis', s=30, alpha=0.8)
            ax3.set_title(
                f'Лучшая по тестированию - Обучающая\nk={test_params["n_clusters"]}, score={silhouette_score(X_train, train_labels_test):.3f}')
            ax3.set_xlabel('Feature 1')
            ax3.set_ylabel('Feature 2')
            plt.colorbar(scatter3, ax=ax3)

            # Лучшая по тестированию - тестовая выборка
            scatter4 = ax4.scatter(X_test[:, 0], X_test[:, 1], c=test_labels_test,
                                   cmap='viridis', s=30, alpha=0.8)
            ax4.set_title(
                f'Лучшая по тестированию - Тестовая\nk={test_params["n_clusters"]}, score={self.best_test_score:.3f}')
            ax4.set_xlabel('Feature 1')
            ax4.set_ylabel('Feature 2')
            plt.colorbar(scatter4, ax=ax4)

            plt.tight_layout()

            # Встраивание в интерфейс
            canvas = FigureCanvasTkAgg(fig, master=self.app.kmeans_best_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as e:
            error_msg = f"Ошибка при построении графиков лучших особей: {str(e)}\n"
            self.app.root.after(0, lambda: self.app.kmeans_log(error_msg))

    def update_best_params_display(self):
        """Обновление отображения лучших параметров"""
        best_text = "=== ЛУЧШИЕ ПАРАМЕТРЫ ===\n\n"

        if self.best_train_params:
            best_text += "=== ЛУЧШАЯ ПО ОБУЧЕНИЮ ===\n"
            best_text += f"n_clusters: {self.best_train_params['n_clusters']}\n"
            best_text += f"init: {self.best_train_params['init']}\n"
            best_text += f"max_iter: {self.best_train_params['max_iter']}\n"
            best_text += f"n_init: {self.best_train_params['n_init']}\n"
            best_text += f"tol: {self.best_train_params['tol']:.6f}\n"
            best_text += f"Silhouette Score: {self.best_train_score:.4f}\n\n"

        if self.best_test_params:
            best_text += "=== ЛУЧШАЯ ПО ТЕСТИРОВАНИЮ ===\n"
            best_text += f"n_clusters: {self.best_test_params['n_clusters']}\n"
            best_text += f"init: {self.best_test_params['init']}\n"
            best_text += f"max_iter: {self.best_test_params['max_iter']}\n"
            best_text += f"n_init: {self.best_test_params['n_init']}\n"
            best_text += f"tol: {self.best_test_params['tol']:.6f}\n"
            best_text += f"Silhouette Score: {self.best_test_score:.4f}\n"

        self.app.root.after(0, lambda: self.update_best_text(best_text))

    def update_best_text(self, text):
        """Обновление текста лучших параметров"""
        self.app.kmeans_best_text.delete("1.0", tk.END)
        self.app.kmeans_best_text.insert(tk.END, text)