from library_project import *

class GAOperators:
    def __init__(self, app):
        self.app = app

    def init_individual(self, icls):
        min_layers = int(self.app.min_layers_entry.get())
        max_layers = int(self.app.max_layers_entry.get())
        min_neurons = int(self.app.min_neurons_entry.get())
        max_neurons = int(self.app.max_neurons_entry.get())
        min_epochs = int(self.app.min_epochs_entry.get())
        max_epochs = int(self.app.max_epochs_entry.get())
        min_lr = float(self.app.min_lr_entry.get())
        max_lr = float(self.app.max_lr_entry.get())

        available_activations = self.app.get_activation_functions()
        if not available_activations:
            available_activations = ['relu']

        n_layers = random.randint(min_layers, max_layers)
        individual = [
            random.uniform(min_lr, max_lr),  # Скорость обучения
            n_layers  # Количество слоев
        ]

        # Добавляем нейроны для каждого слоя
        for _ in range(n_layers):
            individual.append(random.randint(min_neurons, max_neurons))

        # Добавляем функции активации для каждого слоя
        for _ in range(n_layers):
            individual.append(random.randint(0, len(available_activations) - 1))

        # Добавляем количество эпох
        individual.append(random.randint(min_epochs, max_epochs))

        return icls(individual)

    def register_operators(self, toolbox):
        # Регистрация оператора скрещивания
        crossover_method = self.app.crossover_var.get()
        if crossover_method == 'cxBlend':
            toolbox.register("mate", tools.cxBlend, alpha=0.5)
        elif crossover_method == 'cxOnePoint':
            toolbox.register("mate", tools.cxOnePoint)
        elif crossover_method == 'cxTwoPoint':
            toolbox.register("mate", tools.cxTwoPoint)
        elif crossover_method == 'cxUniform':
            toolbox.register("mate", tools.cxUniform, indpb=0.5)
        elif crossover_method == 'cxSimulatedBinary':
            toolbox.register("mate", tools.cxSimulatedBinaryBounded, eta=0.5,
                             low=[0.0001, 1, 4, 0, 10],
                             up=[0.1, 5, 256, len(self.app.get_activation_functions()) - 1, 500])

        # Регистрация оператора мутации
        mutation_method = self.app.mutation_var.get()
        if mutation_method == 'mutGaussian':
            toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=1, indpb=0.2)
        elif mutation_method == 'mutUniformInt':
            min_layers = int(self.app.min_layers_entry.get())
            max_layers = int(self.app.max_layers_entry.get())
            min_neurons = int(self.app.min_neurons_entry.get())
            max_neurons = int(self.app.max_neurons_entry.get())
            min_epochs = int(self.app.min_epochs_entry.get())
            max_epochs = int(self.app.max_epochs_entry.get())
            min_lr = float(self.app.min_lr_entry.get())
            max_lr = float(self.app.max_lr_entry.get())
            act_count = len(self.app.get_activation_functions())

            toolbox.register("mutate", tools.mutUniformInt,
                             low=[min_lr, min_layers, min_neurons, 0, min_epochs],
                             up=[max_lr, max_layers, max_neurons, act_count - 1 if act_count > 0 else 0, max_epochs],
                             indpb=0.2)
        elif mutation_method == 'mutShuffleIndexes':
            toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.2)
        elif mutation_method == 'mutFlipBit':
            toolbox.register("mutate", tools.mutFlipBit, indpb=0.2)
        elif mutation_method == 'mutPolynomialBounded':
            min_layers = int(self.app.min_layers_entry.get())
            max_layers = int(self.app.max_layers_entry.get())
            min_neurons = int(self.app.min_neurons_entry.get())
            max_neurons = int(self.app.max_neurons_entry.get())
            min_epochs = int(self.app.min_epochs_entry.get())
            max_epochs = int(self.app.max_epochs_entry.get())
            min_lr = float(self.app.min_lr_entry.get())
            max_lr = float(self.app.max_lr_entry.get())
            act_count = len(self.app.get_activation_functions())

            toolbox.register("mutate", tools.mutPolynomialBounded,
                             eta=1.0, low=[min_lr, min_layers, min_neurons, 0, min_epochs],
                             up=[max_lr, max_layers, max_neurons, act_count - 1 if act_count > 0 else 0, max_epochs],
                             indpb=0.2)

        # Регистрация оператора селекции
        selection_method = self.app.selection_var.get()
        if selection_method == 'selTournament':
            toolbox.register("select", tools.selTournament, tournsize=3)
        elif selection_method == 'selRoulette':
            toolbox.register("select", tools.selRoulette)
        elif selection_method == 'selBest':
            toolbox.register("select", tools.selBest)
        elif selection_method == 'selRandom':
            toolbox.register("select", tools.selRandom)
        elif selection_method == 'selStochasticUniversalSampling':
            toolbox.register("select", tools.selStochasticUniversalSampling)