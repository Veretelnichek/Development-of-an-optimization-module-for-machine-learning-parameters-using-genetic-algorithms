from deap import base, creator, tools
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf

class MLPEvaluator:
    def __init__(self, app):
        self.app = app

    def eval_mlp(self, individual):
        lr = float(individual[0])
        n_layers = int(individual[1])
        neurons_per_layer = [int(n) for n in individual[2:2 + n_layers]]
        activations_indices = individual[2 + n_layers:2 + 2 * n_layers]
        epochs = int(individual[-1])

        available_activations = self.app.get_activation_functions()
        if not available_activations:
            available_activations = ['relu']  # По умолчанию, если ничего не выбрано

        model = tf.keras.Sequential()
        model.add(tf.keras.layers.Input(shape=(self.app.X_train.shape[1],)))

        for neurons, act_idx in zip(neurons_per_layer, activations_indices):
            activation = available_activations[int(act_idx) % len(available_activations)]
            model.add(tf.keras.layers.Dense(neurons, activation=activation))

        model.add(tf.keras.layers.Dense(1, activation='sigmoid'))

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        history = model.fit(
            self.app.X_train, self.app.y_train,
            epochs=epochs,
            verbose=0,
            validation_data=(self.app.X_test, self.app.y_test)
        )

        y_pred_train = (model.predict(self.app.X_train) > 0.5).astype(int)
        y_pred_test = (model.predict(self.app.X_test) > 0.5).astype(int)

        metrics_train = {
            "accuracy": accuracy_score(self.app.y_train, y_pred_train),
            "precision": precision_score(self.app.y_train, y_pred_train, zero_division=0),
            "recall": recall_score(self.app.y_train, y_pred_train, zero_division=0),
            "f1": f1_score(self.app.y_train, y_pred_train, zero_division=0),
            "cm": confusion_matrix(self.app.y_train, y_pred_train)
        }

        metrics_test = {
            "accuracy": accuracy_score(self.app.y_test, y_pred_test),
            "precision": precision_score(self.app.y_test, y_pred_test, zero_division=0),
            "recall": recall_score(self.app.y_test, y_pred_test, zero_division=0),
            "f1": f1_score(self.app.y_test, y_pred_test, zero_division=0),
            "cm": confusion_matrix(self.app.y_test, y_pred_test)
        }

        return metrics_train, metrics_test, model

    def evaluate(self, individual):
        metrics_train, metrics_test, _ = self.eval_mlp(individual)

        ind_train = creator.IndividualTrain(individual)
        ind_train.fitness.values = (metrics_train['accuracy'],)

        ind_test = creator.IndividualTest(individual)
        ind_test.fitness.values = (metrics_test['accuracy'],)

        return ind_train, ind_test