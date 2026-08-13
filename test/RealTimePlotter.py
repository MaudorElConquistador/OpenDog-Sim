import os
import sys
import numpy as np
import time

from PyQt5 import QtWidgets
from pyqtgraph.Qt import QtCore
import pyqtgraph as pg

class RealTimePlotter:
	def __init__(self, buffer_size=500):
		self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
		self.win = pg.GraphicsLayoutWidget(title="Telemetría del Robot en Tiempo Real")
		self.win.resize(8000, 600)

		self.buffer_size = buffer_size
		self.plot_widgets = {}
		self.curve_groups = {}
		self.data_groups = {}

		p_velocity = self.win.addPlot(title="Velocidad del Robot (eje X)", row=0, col=0, colspan=4)
		p_velocity.setLabel('left', 'Velocidad (m/s)')
		p_velocity.setLabel('bottom', 'Muestras')
		p_velocity.setYRange(-5, 5)
		p_velocity.addLegend()


		self.data_groups['velocity'] = [np.zeros(self.buffer_size)]
		velocity_curve = p_velocity.plot(self.data_groups['velocity'][0], pen=pg.mkPen('g', width=2), name='Velocidad X')
		self.curve_groups['velocity'] = [velocity_curve]

		self.data_groups['forces'] = [np.zeros(self.buffer_size) for _ in range(4)]
		self.curve_groups['forces'] = []

		paw_names = ['Front Left', 'Front Right', 'Back Left', 'Back Right']
		for i, name in enumerate(paw_names):

			p = self.win.addPlot(title=name, row=1, col=i)
			p.setLabel('left', 'Fuerza (Z)')
			p.setLabel('bottom', 'Muestras')
			p.setYRange(-20, 20)
			p.addLegend()

			actual_curve = p.plot(self.data_groups['forces'][i], pen=pg.mkPen('y', width=2), name='Fuerza Z')
			self.curve_groups['forces'].append(actual_curve)

		self.win.show()


	def update_plots(self, force_samples=None, velocity_samples=None):

		if force_samples is not None:
			group_data = self.data_groups['forces']
			group_curves = self.curve_groups['forces']
			for i in range(len(group_curves)):
				group_data[i] = np.roll(group_data[i], -1)
				group_data[i][-1] = force_samples[i]
				group_curves[i].setData(group_data[i])


		if velocity_samples is not None:
			group_data = self.data_groups['velocity']
			group_curves = self.curve_groups['velocity']

			group_data[0] = np.roll(group_data[0], -1)
			group_data[0][-1] = velocity_samples[0]
			group_curves[0].setData(group_data[0])


		self.app.processEvents()

	def close(self):
		print("Cerrando la ventana de la gráfica...")
		self.win.close()
		print("Finalizando el programa.")
		os._exit(0)
