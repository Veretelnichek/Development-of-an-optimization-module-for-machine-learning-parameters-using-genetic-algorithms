from deap import base, creator, tools
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class KNNEvaluator:
    def __init__(self, app):
        self.app = app
        self.available_metrics = ['euclidean', 'manhattan', 'chebyshev', 'minkowski']
        self.available_weights = ['uniform', 'distance']

    def eval_knn(self, individual):
        # Декодируем особь
        k = int(individual[0])
        metric_idx = int(individual[1])
        weights_idx = int(individual[2])

        # Проверяем доступные метрики и веса
        available_metrics = self.app.get_knn_metrics()
        available_weights = self.app.get_knn_weights()

        if not available_metrics:
            available_metrics = ['euclidean']
        if not available_weights:
            available_weights = ['uniform']

        metric = available_metrics[metric_idx % len(available_metrics)]
        weights = available_weights[weights_idx % len(available_weights)]

        # Проверяем данные
        if not hasattr(self.app, 'X_train') or self.app.X_train.shape[1] == 0:
            raise ValueError("Данные не загружены или содержат 0 признаков")

        # Создаем и обучаем модель
        knn = KNeighborsClassifier(
            n_neighbors=k,
            metric=metric,
            weights=weights
        )

        knn.fit(self.app.X_train, self.app.y_train)

        # Предсказания
        y_pred_train = knn.predict(self.app.X_train)
        y_pred_test = knn.predict(self.app.X_test)

        # Метрики для обучения
        metrics_train = {
            "accuracy": accuracy_score(self.app.y_train, y_pred_train),
            "precision": precision_score(self.app.y_train, y_pred_train, average='weighted', zero_division=0),
            "recall": recall_score(self.app.y_train, y_pred_train, average='weighted', zero_division=0),
            "f1": f1_score(self.app.y_train, y_pred_train, average='weighted', zero_division=0),
            "cm": confusion_matrix(self.app.y_train, y_pred_train)
        }

        # Метрики для тестирования
        metrics_test = {
            "accuracy": accuracy_score(self.app.y_test, y_pred_test),
            "precision": precision_score(self.app.y_test, y_pred_test, average='weighted', zero_division=0),
            "recall": recall_score(self.app.y_test, y_pred_test, average='weighted', zero_division=0),
            "f1": f1_score(self.app.y_test, y_pred_test, average='weighted', zero_division=0),
            "cm": confusion_matrix(self.app.y_test, y_pred_test)
        }

        return metrics_train, metrics_test, knn

    def evaluate(self, individual):
        try:
            self.app.root.after(0, lambda: self.app.knn_log(
                f"Оценка особи: k={individual[0]}, metric_idx={individual[1]}, weights_idx={individual[2]}"))

            metrics_train, metrics_test, _ = self.eval_knn(individual)

            ind_train = creator.IndividualTrain(individual)
            ind_train.fitness.values = (metrics_train['accuracy'],)

            ind_test = creator.IndividualTest(individual)
            ind_test.fitness.values = (metrics_test['accuracy'],)

            return ind_train, ind_test

        except Exception as e:
            self.app.root.after(0, lambda: self.app.knn_log(f"Ошибка в evaluate: {e}"))
            # В случае ошибки возвращаем нулевую приспособленность
            ind_train = creator.IndividualTrain(individual)
            ind_train.fitness.values = (0.0,)

            ind_test = creator.IndividualTest(individual)
            ind_test.fitness.values = (0.0,)

            return ind_train, ind_test

        except Exception as e:
            # В случае ошибки возвращаем нулевую приспособленность
            ind_train = creator.IndividualTrain(individual)
            ind_train.fitness.values = (0.0,)

            ind_test = creator.IndividualTest(individual)
            ind_test.fitness.values = (0.0,)

            return ind_train, ind_test