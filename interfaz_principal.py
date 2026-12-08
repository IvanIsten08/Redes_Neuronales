# interfaz_principal.py
from red_neuronal import RedNeuronal
import json
import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pygame
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from pista import Pista
from auto import Auto
from algoritmo_genetico import AlgoritmoGenetico


class AplicacionNeuroevolucion:
    ANCHO_PISTA = 820
    ALTO_PISTA = 600
    MAX_FRAMES_GEN = 1100  # Límite de pasos por generación (~3-4 vueltas)

    def __init__(self, root):
        self.root = root
        self.root.title("Trabajo Final IA - Neuroevolución: Auto Autónomo (AG + MLP)")
        self.root.geometry("1340x720")
        self.root.configure(bg="#1e2128")

        # Estado de la simulación
        self.pistas = {
            "Circuito Óvalo (Entrenamiento)": Pista.crear_pista_circuito(),
            "Pista Horquilla (Prueba / Generalización)": Pista.crear_pista_prueba()
        }
        self.pista_actual = self.pistas["Circuito Óvalo (Entrenamiento)"]
        self.modo_prueba_individual = False
        self.pausado = False
        self.frame_actual = 0

        # Inicializar AG y Población
        num_genes = RedNeuronal(Auto.ARQUITECTURA).num_genes
        self.ag = AlgoritmoGenetico(
            tam_poblacion=50,
            num_genes=num_genes,
            tasa_mutacion=0.15,
            elitismo_pct=0.10
            )
        self.autos = []
        self._crear_poblacion_autos()

        # Construir GUI (Tkinter + Pygame + Matplotlib)
        self._construir_interfaz()
        self._inicializar_pygame()

        # Iniciar bucle principal
        self.root.protocol("WM_DELETE_WINDOW", self._cerrar_aplicacion)
        self._actualizar_bucle()

    def _construir_interfaz(self):
        # Panel Izquierdo: Lienzo de Pygame
        frame_izq = tk.Frame(self.root, bg="#1e2128")
        frame_izq.pack(side=tk.LEFT, padx=10, pady=10, fill=tk.BOTH)

        self.canvas_pygame = tk.Frame(frame_izq, width=self.ANCHO_PISTA, height=self.ALTO_PISTA, bg="black")
        self.canvas_pygame.pack()

        # Barra de estado inferior bajo la pista
        self.lbl_estado = tk.Label(
            frame_izq,
            text="Generación: 0 | Vivos: 40/40 | Mejor Aptitud Histórica: 0.0",
            font=("Consolas", 11, "bold"),
            fg="#61dafb",
            bg="#1e2128"
        )
        self.lbl_estado.pack(pady=6, anchor="w")

        # Panel Derecho: Controles del AG, Persistencia y Gráfico
        frame_der = tk.Frame(self.root, bg="#282c34", padx=12, pady=10)
        frame_der.pack(side=tk.RIGHT, padx=10, pady=10, fill=tk.BOTH, expand=True)

        # --- Sección 1: Controles de Simulación y Pista ---
        lbl_titulo_sim = tk.Label(frame_der, text="CONTROL DE SIMULACIÓN Y PISTA", font=("Segoe UI", 10, "bold"), fg="#abb2bf", bg="#282c34")
        lbl_titulo_sim.pack(anchor="w", pady=(0, 4))

        frame_pista = tk.Frame(frame_der, bg="#282c34")
        frame_pista.pack(fill=tk.X, pady=3)
        tk.Label(frame_pista, text="Pista:", fg="white", bg="#282c34").pack(side=tk.LEFT)
        self.combo_pista = ttk.Combobox(frame_pista, values=list(self.pistas.keys()), state="readonly", width=34)
        self.combo_pista.current(0)
        self.combo_pista.pack(side=tk.RIGHT)
        self.combo_pista.bind("<<ComboboxSelected>>", self._cambiar_pista)

        frame_botones_sim = tk.Frame(frame_der, bg="#282c34")
        frame_botones_sim.pack(fill=tk.X, pady=6)

        self.btn_pausa = tk.Button(frame_botones_sim, text="⏸ Pausar", command=self._toggle_pausa, bg="#e5c07b", fg="black", font=("Segoe UI", 9, "bold"), width=12)
        self.btn_pausa.pack(side=tk.LEFT, padx=2)

        btn_reiniciar = tk.Button(frame_botones_sim, text="🔄 Reiniciar AG", command=self._reiniciar_evolucion, bg="#e06c75", fg="white", font=("Segoe UI", 9, "bold"), width=14)
        btn_reiniciar.pack(side=tk.LEFT, padx=2)

        # Control de velocidad (frames por tick)
        frame_vel = tk.Frame(frame_der, bg="#282c34")
        frame_vel.pack(fill=tk.X, pady=2)
        tk.Label(frame_vel, text="Velocidad Simulación:", fg="white", bg="#282c34").pack(side=tk.LEFT)
        self.var_velocidad = tk.IntVar(value=1)
        for texto, val in [("1x", 1), ("5x", 5), ("10x", 10)]:
            tk.Radiobutton(
                frame_vel, text=texto, variable=self.var_velocidad, value=val,
                bg="#282c34", fg="#98c379", selectcolor="#1e2128", activebackground="#282c34"
            ).pack(side=tk.LEFT, padx=6)

        ttk.Separator(frame_der, orient="horizontal").pack(fill=tk.X, pady=8)

        # --- Sección 2: Parámetros del Algoritmo Genético ---
        lbl_titulo_ag = tk.Label(frame_der, text="PARÁMETROS DEL ALGORITMO GENÉTICO", font=("Segoe UI", 10, "bold"), fg="#abb2bf", bg="#282c34")
        lbl_titulo_ag.pack(anchor="w", pady=(0, 4))

        self.var_poblacion = tk.IntVar(value=50)
        self.var_mutacion = tk.DoubleVar(value=0.12)
        self.var_elitismo = tk.DoubleVar(value=0.10)

        self._crear_slider(frame_der, "Tamaño de Población:", self.var_poblacion, 10, 100, 5, self._aplicar_parametros_ag)
        self._crear_slider(frame_der, "Tasa de Mutación:", self.var_mutacion, 0.01, 0.50, 0.01, self._aplicar_parametros_ag)
        self._crear_slider(frame_der, "Elitismo (%):", self.var_elitismo, 0.02, 0.40, 0.02, self._aplicar_parametros_ag)

        ttk.Separator(frame_der, orient="horizontal").pack(fill=tk.X, pady=8)

        # --- Sección 3: Guardar y Probar Mejor Auto ---
        lbl_titulo_io = tk.Label(frame_der, text="EVALUACIÓN Y PERSISTENCIA DEL MEJOR AUTO", font=("Segoe UI", 10, "bold"), fg="#abb2bf", bg="#282c34")
        lbl_titulo_io.pack(anchor="w", pady=(0, 4))

        frame_io = tk.Frame(frame_der, bg="#282c34")
        frame_io.pack(fill=tk.X, pady=4)

        btn_guardar = tk.Button(frame_io, text="💾 Guardar Mejor Auto", command=self._guardar_mejor_auto, bg="#98c379", fg="black", font=("Segoe UI", 9, "bold"))
        btn_guardar.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)

        btn_cargar = tk.Button(frame_io, text="📂 Cargar y Probar Auto", command=self._cargar_y_probar_auto, bg="#61dafb", fg="black", font=("Segoe UI", 9, "bold"))
        btn_cargar.pack(side=tk.LEFT, padx=2, expand=True, fill=tk.X)

        self.btn_volver_entreno = tk.Button(
            frame_der, text="↩ Volver a Modo Evolución (Población completa)",
            command=self._volver_a_evolucion, bg="#c678dd", fg="white", font=("Segoe UI", 9, "bold")
        )

        # --- Sección 4: Gráfico Matplotlib (Aptitud Máxima y Promedio) ---
        self.figura = Figure(figsize=(4.6, 2.7), dpi=95, facecolor="#282c34")
        self.ax = self.figura.add_subplot(111)
        self._estilizar_grafico()

        self.canvas_mpl = FigureCanvasTkAgg(self.figura, master=frame_der)
        self.canvas_mpl.get_tk_widget().pack(fill=tk.BOTH, expand=True, pady=(8, 0))

    def _crear_slider(self, padre, etiqueta, variable, desde, hasta, resolucion, comando):
        frame = tk.Frame(padre, bg="#282c34")
        frame.pack(fill=tk.X, pady=2)
        tk.Label(frame, text=etiqueta, fg="white", bg="#282c34", width=20, anchor="w").pack(side=tk.LEFT)
        slider = tk.Scale(
            frame, from_=desde, to=hasta, resolution=resolucion, orient=tk.HORIZONTAL,
            variable=variable, command=lambda _: comando(), bg="#282c34", fg="white",
            highlightthickness=0, troughcolor="#1e2128", length=180
        )
        slider.pack(side=tk.RIGHT)

    def _estilizar_grafico(self):
        self.ax.clear()
        self.ax.set_facecolor("#1e2128")
        self.ax.set_title("Evolución de Aptitud por Generación", color="white", fontsize=10, fontweight="bold")
        self.ax.set_xlabel("Generación", color="#abb2bf", fontsize=8)
        self.ax.set_ylabel("Aptitud (Fitness)", color="#abb2bf", fontsize=8)
        self.ax.tick_params(colors="#abb2bf", labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color("#4b5263")
        self.ax.grid(True, linestyle="--", alpha=0.25, color="#abb2bf")

    def _actualizar_grafico(self):
        self._estilizar_grafico()
        if self.ag.historial_max:
            gens = range(len(self.ag.historial_max))
            self.ax.plot(gens, self.ag.historial_max, label="Aptitud Máxima", color="#e5c07b", linewidth=2)
            self.ax.plot(gens, self.ag.historial_prom, label="Aptitud Promedio", color="#61dafb", linewidth=1.5, linestyle="--")
            self.ax.legend(loc="upper left", facecolor="#282c34", edgecolor="#4b5263", labelcolor="white", fontsize=8)
        self.figura.tight_layout()
        self.canvas_mpl.draw_idle()

    def _inicializar_pygame(self):
        import os
        self.root.update()  # Fuerza a Tkinter a asignar el tamaño real (820x600) antes de embeber Pygame
        os.environ["SDL_WINDOWID"] = str(self.canvas_pygame.winfo_id())
        os.environ["SDL_VIDEODRIVER"] = "windib"
        pygame.display.init()
        self.pantalla = pygame.display.set_mode((self.ANCHO_PISTA, self.ALTO_PISTA))

    def _crear_poblacion_autos(self):
        # Si estamos entrenando, arrancamos cada generación en el Circuito 1 (sub-etapa 0)
        en_modo_entrenamiento = not hasattr(self, "combo_pista") or self.combo_pista.current() == 0
        if not self.modo_prueba_individual and en_modo_entrenamiento:
            self.sub_etapa_pista = 0
            self.aptitudes_acumuladas = np.zeros(len(self.ag.poblacion), dtype=float)
            self.pista_actual = Pista.crear_pista_circuito()

        self.autos = [Auto(self.pista_actual, cromosoma=crom) for crom in self.ag.poblacion]
        if self.modo_prueba_individual and self.autos:
            self.autos[0].reiniciar(ruido_inicio=False)
        self.frame_actual = 0

    def _aplicar_parametros_ag(self):
        self.ag.actualizar_parametros(
            tam_poblacion=self.var_poblacion.get(),
            tasa_mutacion=self.var_mutacion.get(),
            elitismo_pct=self.var_elitismo.get()
        )

    def _toggle_pausa(self):
        self.pausado = not self.pausado
        self.btn_pausa.config(text="▶ Reanudar" if self.pausado else "⏸ Pausar")

    def _cambiar_pista(self, _evento=None):
        nombre = self.combo_pista.get()
        self.pista_actual = self.pistas[nombre]
        if self.modo_prueba_individual:
            self.autos = [Auto(self.pista_actual, cromosoma=self.ag.mejor_cromosoma)]
            self.frame_actual = 0
        else:
            self._crear_poblacion_autos()

    def _reiniciar_evolucion(self):
        self._volver_a_evolucion(reiniciar_ag=True)

    def _volver_a_evolucion(self, reiniciar_ag=False):
        self.modo_prueba_individual = False
        self.btn_volver_entreno.pack_forget()
        if reiniciar_ag:
            num_genes = RedNeuronal(Auto.ARQUITECTURA).num_genes
            self.ag = AlgoritmoGenetico(
                tam_poblacion=50,
                num_genes=num_genes,
                tasa_mutacion=0.15,
                elitismo_pct=0.10
                )
            self._actualizar_grafico()
        self._crear_poblacion_autos()

    def _guardar_mejor_auto(self):
        ruta = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("Modelo Neuroevolución JSON", "*.json")],
            initialfile="mejor_auto.json",
            title="Guardar cerebro del mejor auto"
        )
        if not ruta:
            return
        datos = {
            "arquitectura": list(Auto.ARQUITECTURA),
            "generacion": self.ag.generacion,
            "mejor_aptitud": float(self.ag.mejor_aptitud),
            "cromosoma": self.ag.mejor_cromosoma.tolist()
        }
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=2)
        messagebox.showinfo("Guardado exitoso", f"Mejor auto guardado correctamente.\nAptitud histórica: {self.ag.mejor_aptitud:.1f}")

    def _cargar_y_probar_auto(self):
        ruta = filedialog.askopenfilename(
            filetypes=[("Modelo Neuroevolución JSON", "*.json")],
            title="Seleccionar archivo del mejor auto"
        )
        if not ruta:
            return
        try:
            with open(ruta, "r", encoding="utf-8") as f:
                datos = json.load(f)
            cromosoma = np.array(datos["cromosoma"], dtype=float)
            self.ag.mejor_cromosoma = cromosoma
            self.ag.mejor_aptitud = datos.get("mejor_aptitud", 0.0)

            # Cambiamos automáticamente a la pista de prueba nueva para validar generalización
            self.combo_pista.set("Pista Horquilla (Prueba / Generalización)")
            self.pista_actual = self.pistas["Pista Horquilla (Prueba / Generalización)"]
            self.modo_prueba_individual = True
            self.autos = [Auto(self.pista_actual, cromosoma=cromosoma)]
            self.frame_actual = 0
            self.btn_volver_entreno.pack(fill=tk.X, pady=(4, 0))
            messagebox.showinfo(
                "Modo Prueba Activado",
                f"Auto cargado (Aptitud entrenamiento: {self.ag.mejor_aptitud:.1f}).\n"
                "Probando generalización en pista nueva (Horquilla)."
            )
        except Exception as e:
            messagebox.showerror("Error al cargar", f"No se pudo cargar el archivo:\n{e}")

    def _actualizar_simulacion(self):
        pasos = self.var_velocidad.get()
        for _ in range(pasos):
            vivos = 0
            for auto in self.autos:
                if auto.vivo:
                    auto.actualizar()
                    vivos += 1

            self.frame_actual += 1

            if self.modo_prueba_individual:
                if vivos == 0 or self.frame_actual >= 2500:
                    self.autos[0].reiniciar(ruido_inicio=False)
                    self.frame_actual = 0
            else:
                if vivos == 0 or self.frame_actual >= self.MAX_FRAMES_GEN:
                    aptitudes_ronda = np.array([a.calcular_aptitud() for a in self.autos])
                    en_modo_entrenamiento = self.combo_pista.current() == 0

                    if en_modo_entrenamiento and getattr(self, "sub_etapa_pista", 0) == 0:
                        # Guardamos el puntaje del Circuito 1 y pasamos al Circuito 2 (esquinas 90°)
                        self.aptitudes_acumuladas = aptitudes_ronda
                        self.sub_etapa_pista = 1
                        self.pista_actual = Pista.crear_pista_entrenamiento_2()
                        self.autos = [Auto(self.pista_actual, cromosoma=crom) for crom in self.ag.poblacion]
                        self.frame_actual = 0
                    else:
                        # Sumamos ambas pistas y evolucionamos una generación real
                        aptitud_total = (self.aptitudes_acumuladas + aptitudes_ronda) if en_modo_entrenamiento else aptitudes_ronda
                        self.ag.evolucionar(aptitud_total)
                        self._actualizar_grafico()
                        self._crear_poblacion_autos()
                    break

    def _dibujar_pygame(self):
        self.pantalla.fill((24, 27, 34))

        # 1. Dibujar checkpoints tenues
        for cp1, cp2 in self.pista_actual.checkpoints:
            pygame.draw.line(self.pantalla, (45, 65, 55), cp1, cp2, 1)

        # 2. Dibujar paredes de la pista
        for p1, p2 in self.pista_actual.segmentos:
            pygame.draw.line(self.pantalla, (225, 228, 232), p1, p2, 3)

        # 3. Identificar al mejor auto vivo para dibujar sus sensores y destacarlo
        mejor_auto = None
        mejor_fit = -1.0
        vivos_count = 0
        for auto in self.autos:
            if auto.vivo:
                vivos_count += 1
                fit = auto.calcular_aptitud()
                if fit > mejor_fit:
                    mejor_fit = fit
                    mejor_auto = auto

        # 4. Dibujar todos los autos
        for auto in self.autos:
            if auto is mejor_auto:
                continue
            color = (70, 160, 230) if auto.vivo else (140, 45, 50)
            pygame.draw.circle(self.pantalla, color, auto.pos.astype(int), 8)

        # 5. Dibujar sensores y cuerpo del líder actual (dorado)
        if mejor_auto is not None:
            for punto in mejor_auto.puntos_impacto:
                pygame.draw.line(self.pantalla, (0, 210, 120), mejor_auto.pos, punto, 1)
                pygame.draw.circle(self.pantalla, (255, 90, 90), punto.astype(int), 3)

            pygame.draw.circle(self.pantalla, (245, 195, 65), mejor_auto.pos.astype(int), 10)
            frente = mejor_auto.pos + np.array([math.cos(mejor_auto.angulo), math.sin(mejor_auto.angulo)]) * 15
            pygame.draw.line(self.pantalla, (255, 255, 255), mejor_auto.pos, frente, 2)

        pygame.display.flip()

        # Actualizar barra de texto superior/inferior
        if self.modo_prueba_individual:
            fit_actual = self.autos[0].calcular_aptitud()
            self.lbl_estado.config(
                text=f"MODO PRUEBA (Pista Nueva) | Aptitud Actual: {fit_actual:.1f} | Checkpoints: {self.autos[0].checkpoints_cruzados}"
            )
        else:
            self.lbl_estado.config(
                text=f"Generación: {self.ag.generacion} | Autos Vivos: {vivos_count}/{len(self.autos)} | "
                     f"Mejor Histórica: {max(0.0, self.ag.mejor_aptitud):.1f}"
            )

    def _actualizar_bucle(self):
        if not self.pausado:
            self._actualizar_simulacion()
        self._dibujar_pygame()
        self.root.after(16, self._actualizar_bucle)  # ~60 FPS

    def _cerrar_aplicacion(self):
        pygame.quit()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AplicacionNeuroevolucion(root)
    root.mainloop()