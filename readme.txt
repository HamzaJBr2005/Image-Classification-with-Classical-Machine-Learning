How to run it

1. Unzip and install (needs Python 3.10 or newer)

bash :
cd image-classification-ml
pip install -r requirements.txt

2. Re-create the dataset. The zip doesn't include it, so this downloads Fashion-MNIST (about 30 MB, needs internet).

bash :
python main.py prepare

3. Open the app (the trained models are already in the zip)

bash :
streamlit run app.py

It opens in your browser at http://localhost:8501


1. Create the venv in your home folder

Your project is on a mounted drive (/run/...). Virtual environments can fail there, so keep the venv in ~:

bash
sudo apt install python3-venv -y      # only if the next command complains
python3 -m venv ~/mlenv
source ~/mlenv/bin/activate

Your prompt should now start with (mlenv).

2. Install the requirements (from the project folder)

bash
cd "/run/…/image-classification-ml"   # your project folder, as before
pip install -r requirements.txt

This takes a few minutes. You can skip jupyter to speed it up by removing that line from requirements.txt. It's only needed for the notebook.

3. Run the project

bash
python main.py prepare
streamlit run app.py

Then open http://localhost:8501 in your browser.
