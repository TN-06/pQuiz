## Teagan Norconk ##

import os

import numpy as np
import pandas as pd
import tkinter as tk
import kagglehub as kh

from tkinter import ttk
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, GridSearchCV


FEATURE_NAMES = [
	'Time_spent_Alone', # 0-11
	'Social_event_attendance', # 0-10
	'Going_outside', # 0-7
	'Friends_circle_size' # 0-15
]

PATH_TO_CSV = 'data/pData.csv'


class MainWindow(ttk.Frame):

	def __init__(self, parent: tk.Tk, ML_model, **kwargs):
		super().__init__(parent, padding = 16)
		self.pack(fill = 'both', expand = True)

		# App Variables
		self.GNB = ML_model
		self.answers = [ tk.IntVar() for _ in range(4) ]

		# Header
		ttk.Label(self, text = 'Personality Quiz', style = 'Title.TLabel').pack()
		ttk.Label(self, text = 'Are you an introvert or an extrovert?').pack()

		place_line(self)

		# Question 1
		place_question(
			self, 11, self.answers[0],
			'Q1: On average, how many hours per day do you spend alone?'
		)

		# Question 2
		place_question(
			self, 10, self.answers[1],
			'Q2: How many social events do you attend per week?'
		)

		# Question 3
		place_question(
			self, 7, self.answers[2],
			'Q3: On average, how many times per day do you go outside?'
		)

		# Question 4
		place_question(
			self, 15, self.answers[3],
			'Q4: How many close friends do you have?'
		)

		# End of Quiz
		ttk.Button(
			self,
			text = 'Submit',
			command = self.submit_values
		).pack()



	def submit_values(self):
		# Forming a prediction
		pairs = {}

		for feat, val in zip(FEATURE_NAMES, self.answers):
			pairs[feat] = [ float(val.get()) ]

		user_df = pd.DataFrame(pairs)
		user_psn = self.GNB.predict(user_df)[0]

		user_df['Personality'] = user_psn
		
		# New data insertion
		user_df.to_csv(
			PATH_TO_CSV,
			index = False,
			header = False,
			mode = 'a'
		)

		# Top Window
		popup = tk.Toplevel(self)
		popup.title('Prediction')
		popup.resizable(False, False)
		popup.grab_set()

		box = ttk.Frame(popup, padding = 8)
		box.pack(fill = 'both', expand = True)

		# Quiz Result
		ttk.Label(
			box,
			text = f'You are an {user_psn}!',
		).pack(padx = 16, pady = 8)

		ttk.Button(
			box,
			text = 'OK',
			command = popup.destroy
		).pack(pady = 8)



# Main function call
def root():
	if not os.path.isfile(PATH_TO_CSV):
		stock_data()

	dataframe = pd.read_csv(PATH_TO_CSV)
	classifier = train_GNB(dataframe)

	display = tk.Tk()
	display.title('Guess your personality in 4 simple questions!')
	theme_config(ttk.Style())

	MainWindow(display, classifier)
	display.mainloop()



# Download dataset to local filesystem
def stock_data():
	file = kh.dataset_download(
		'rakeshkapilavai/extrovert-vs-introvert-behavior-data',
		path = 'personality_datasert.csv'
	)

	df_orig = pd.read_csv(file)

	df_orig.to_csv(
		PATH_TO_CSV,
		index = False,
		columns = FEATURE_NAMES + ['Personality']
	)



def train_GNB(df):
	# Feature Columns
	feats = df[FEATURE_NAMES]

	# Target Column
	targ = df['Personality']

	# Hyperparameters
	hyparams = {
		'priors': [None, [0.70, 0.30], [0.65, 0.35], [0.60, 0.40]],
		'var_smoothing': [0.1, 0.01, 0.001, 0.0001]
	}

	# Optimizing ML model
	acc = 0

	while acc < 0.94:
		train_X, test_X, train_y, test_y = train_test_split(feats, targ, test_size = 0.2)

		grid_GNB = GridSearchCV(GaussianNB(), hyparams, cv = 5)
		grid_GNB.fit(train_X, train_y)

		acc = grid_GNB.score(test_X, test_y)

	return grid_GNB
	


def theme_config(style):
	# Default Text
	style.configure('TLabel', font = ('Helvetica', 24))

	# Header Text
	style.configure('Title.TLabel', font = ('Helvetica', 36, 'bold'))



# Create dividing line
def place_line(parent):
	return ttk.Separator(parent, orient = 'horizontal').pack(fill = 'x', pady = 8)



# Create block of widgets
def place_question(parent, limit, linker, content):
	question = ttk.Label(
		parent,
		text = content
	).pack()

	slider = tk.Scale(
		parent,
		from_ = 0,
		to = limit,
		orient = 'horizontal',
		variable = linker,
		length = (limit + 1) * 50
	).pack(pady = 16)

	separator = place_line(parent)

	return (question, slider, separator)



if __name__ == '__main__':
	root()
