from library_project import *


def create_kmeans_tab(app):
    main_frame = ctk.CTkFrame(app.kmeans_tab)
    main_frame.pack(fill="both", expand=True, padx=10, pady=10)

    # Левая панель с настройками
    settings_frame = ctk.CTkFrame(main_frame, width=350)
    settings_frame.pack(side="left", fill="y", padx=5, pady=5)
    settings_frame.pack_propagate(False)

    # Правая панель с результатами
    results_frame = ctk.CTkFrame(main_frame)
    results_frame.pack(side="right", fill="both", expand=True, padx=5, pady=5)

    # Настройки ГА для K-means
    ga_frame = ctk.CTkFrame(settings_frame)
    ga_frame.pack(fill="x", padx=5, pady=5)

    ctk.CTkLabel(ga_frame, text="Настройки ГА для K-means", font=("Arial", 14, "bold")).pack(anchor="w")

    # Параметры ГА
    ctk.CTkLabel(ga_frame, text="Поколения:").pack(anchor="w")
    app.kmeans_gen_entry = ctk.CTkEntry(ga_frame)
    app.kmeans_gen_entry.insert(0, "10")
    app.kmeans_gen_entry.pack(fill="x")

    ctk.CTkLabel(ga_frame, text="Размер популяции:").pack(anchor="w")
    app.kmeans_pop_entry = ctk.CTkEntry(ga_frame)
    app.kmeans_pop_entry.insert(0, "20")
    app.kmeans_pop_entry.pack(fill="x")

    # Методы скрещивания
    ctk.CTkLabel(ga_frame, text="Метод скрещивания:").pack(anchor="w", pady=(10, 0))
    app.kmeans_crossover_var = tk.StringVar(value='cxTwoPoint')
    crossover_options = ['cxBlend', 'cxOnePoint', 'cxTwoPoint', 'cxUniform', 'cxSimulatedBinary']
    crossover_menu = ctk.CTkOptionMenu(ga_frame, variable=app.kmeans_crossover_var, values=crossover_options)
    crossover_menu.pack(fill="x")

    # Методы мутации
    ctk.CTkLabel(ga_frame, text="Метод мутации:").pack(anchor="w", pady=(10, 0))
    app.kmeans_mutation_var = tk.StringVar(value='mutUniformInt')
    mutation_options = ['mutGaussian', 'mutUniformInt', 'mutShuffleIndexes', 'mutFlipBit', 'mutPolynomialBounded']
    mutation_menu = ctk.CTkOptionMenu(ga_frame, variable=app.kmeans_mutation_var, values=mutation_options)
    mutation_menu.pack(fill="x")

    # Методы селекции
    ctk.CTkLabel(ga_frame, text="Метод селекции:").pack(anchor="w", pady=(10, 0))
    app.kmeans_selection_var = tk.StringVar(value='selTournament')
    selection_options = ['selTournament', 'selRoulette', 'selBest', 'selRandom', 'selStochasticUniversalSampling']
    selection_menu = ctk.CTkOptionMenu(ga_frame, variable=app.kmeans_selection_var, values=selection_options)
    selection_menu.pack(fill="x")

    # Диапазон n_clusters
    ctk.CTkLabel(ga_frame, text="Диапазон n_clusters (мин/макс):").pack(anchor="w", pady=(10, 0))
    k_range_frame = ctk.CTkFrame(ga_frame, fg_color="transparent")
    k_range_frame.pack(fill="x")
    app.kmeans_min_k_entry = ctk.CTkEntry(k_range_frame, width=60)
    app.kmeans_min_k_entry.insert(0, "2")
    app.kmeans_min_k_entry.pack(side="left", padx=2)
    app.kmeans_max_k_entry = ctk.CTkEntry(k_range_frame, width=60)
    app.kmeans_max_k_entry.insert(0, "10")
    app.kmeans_max_k_entry.pack(side="left", padx=2)

    # Диапазон max_iter
    ctk.CTkLabel(ga_frame, text="Диапазон max_iter (мин/макс):").pack(anchor="w", pady=(10, 0))
    iter_range_frame = ctk.CTkFrame(ga_frame, fg_color="transparent")
    iter_range_frame.pack(fill="x")
    app.kmeans_min_iter_entry = ctk.CTkEntry(iter_range_frame, width=60)
    app.kmeans_min_iter_entry.insert(0, "100")
    app.kmeans_min_iter_entry.pack(side="left", padx=2)
    app.kmeans_max_iter_entry = ctk.CTkEntry(iter_range_frame, width=60)
    app.kmeans_max_iter_entry.insert(0, "500")
    app.kmeans_max_iter_entry.pack(side="left", padx=2)

    # Диапазон n_init
    ctk.CTkLabel(ga_frame, text="Диапазон n_init (мин/макс):").pack(anchor="w", pady=(10, 0))
    n_init_range_frame = ctk.CTkFrame(ga_frame, fg_color="transparent")
    n_init_range_frame.pack(fill="x")
    app.kmeans_min_n_init_entry = ctk.CTkEntry(n_init_range_frame, width=60)
    app.kmeans_min_n_init_entry.insert(0, "1")
    app.kmeans_min_n_init_entry.pack(side="left", padx=2)
    app.kmeans_max_n_init_entry = ctk.CTkEntry(n_init_range_frame, width=60)
    app.kmeans_max_n_init_entry.insert(0, "10")
    app.kmeans_max_n_init_entry.pack(side="left", padx=2)

    # Диапазон tol
    ctk.CTkLabel(ga_frame, text="Диапазон tol (мин/макс):").pack(anchor="w", pady=(10, 0))
    tol_range_frame = ctk.CTkFrame(ga_frame, fg_color="transparent")
    tol_range_frame.pack(fill="x")
    app.kmeans_min_tol_entry = ctk.CTkEntry(tol_range_frame, width=60)
    app.kmeans_min_tol_entry.insert(0, "1e-6")
    app.kmeans_min_tol_entry.pack(side="left", padx=2)
    app.kmeans_max_tol_entry = ctk.CTkEntry(tol_range_frame, width=60)
    app.kmeans_max_tol_entry.insert(0, "1e-2")
    app.kmeans_max_tol_entry.pack(side="left", padx=2)

    # Метод инициализации
    ctk.CTkLabel(ga_frame, text="Метод инициализации:").pack(anchor="w", pady=(10, 0))
    app.kmeans_init_var = tk.StringVar(value='k-means++')
    init_options = ['k-means++', 'random']
    init_menu = ctk.CTkOptionMenu(ga_frame, variable=app.kmeans_init_var, values=init_options)
    init_menu.pack(fill="x")

    # Кнопки управления
    button_frame = ctk.CTkFrame(settings_frame)
    button_frame.pack(fill="x", padx=5, pady=5)

    app.kmeans_load_button = ctk.CTkButton(button_frame, text="Загрузить CSV", command=app.load_csv_kmeans)
    app.kmeans_load_button.pack(fill="x", pady=2)

    app.kmeans_run_ga_button = ctk.CTkButton(button_frame, text="Запустить ГА", command=app.start_kmeans_ga)
    app.kmeans_run_ga_button.pack(fill="x", pady=2)

    app.kmeans_stop_ga_button = ctk.CTkButton(button_frame, text="Остановить", command=app.stop_kmeans_ga,
                                              state="disabled")
    app.kmeans_stop_ga_button.pack(fill="x", pady=2)

    # Визуализация
    viz_frame = ctk.CTkFrame(settings_frame)
    viz_frame.pack(fill="x", padx=5, pady=5)

    app.kmeans_show_original_var = tk.IntVar(value=1)
    app.kmeans_show_clusters_var = tk.IntVar(value=1)

    ctk.CTkCheckBox(viz_frame, text="Показывать исходные данные", variable=app.kmeans_show_original_var).pack(
        anchor="w")
    ctk.CTkCheckBox(viz_frame, text="Показывать кластеры", variable=app.kmeans_show_clusters_var).pack(anchor="w")

    # Правая панель с вкладками
    notebook = ttk.Notebook(results_frame)
    notebook.pack(fill="both", expand=True, padx=5, pady=5)

    # Вкладка с графиками
    plots_tab = ctk.CTkFrame(notebook)
    notebook.add(plots_tab, text="Графики")

    # Вкладка с логами
    log_tab = ctk.CTkFrame(notebook)
    notebook.add(log_tab, text="Логи")

    # Вкладка с лучшими параметрами
    best_tab = ctk.CTkFrame(notebook)
    notebook.add(best_tab, text="Лучшие параметры")

    # Графики на вкладке графиков
    plots_container = ctk.CTkFrame(plots_tab)
    plots_container.pack(fill="both", expand=True, padx=5, pady=5)

    # Верхний ряд: исходные данные + текущая особь
    top_row = ctk.CTkFrame(plots_container)
    top_row.pack(fill="x", pady=5)

    # Исходные данные
    app.kmeans_original_frame = ctk.CTkFrame(top_row, height=300)
    app.kmeans_original_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.kmeans_original_frame.pack_propagate(False)
    ctk.CTkLabel(app.kmeans_original_frame, text="Исходные данные").pack()

    # Текущая особь
    app.kmeans_current_frame = ctk.CTkFrame(top_row, height=300)
    app.kmeans_current_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.kmeans_current_frame.pack_propagate(False)
    ctk.CTkLabel(app.kmeans_current_frame, text="Текущая особь").pack()

    # Нижний ряд: лучшие параметры
    bottom_row = ctk.CTkFrame(plots_container)
    bottom_row.pack(fill="x", pady=5)

    # Лучшие параметры
    app.kmeans_best_frame = ctk.CTkFrame(bottom_row, height=300)
    app.kmeans_best_frame.pack(side="left", fill="both", expand=True, padx=5)
    app.kmeans_best_frame.pack_propagate(False)
    ctk.CTkLabel(app.kmeans_best_frame, text="Лучшие параметры").pack()

    # Лог на вкладке логов
    log_frame = ctk.CTkFrame(log_tab)
    log_frame.pack(fill="both", expand=True, padx=5, pady=5)

    app.kmeans_log_text = tk.Text(log_frame, font=('Courier', 10))
    app.kmeans_log_text.pack(fill="both", expand=True)

    scrollbar = tk.Scrollbar(log_frame, command=app.kmeans_log_text.yview)
    scrollbar.pack(side="right", fill='y')
    app.kmeans_log_text['yscrollcommand'] = scrollbar.set

    # Лучшие результаты на отдельной вкладке
    best_frame = ctk.CTkFrame(best_tab)
    best_frame.pack(fill="both", expand=True, padx=5, pady=5)

    app.kmeans_best_text = tk.Text(best_frame, height=15, font=('Courier', 10))
    app.kmeans_best_text.pack(fill="both", expand=True, padx=5, pady=5)