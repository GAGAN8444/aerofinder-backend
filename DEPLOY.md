# 🚀 How to Make AeroFinder Global

To make your flight search engine accessible to anyone with an internet connection, follow these steps.

## Part 1: Deploy the Backend (FastAPI + ML)

We will use **Railway** (easiest) or **Render**.

1. **Create a GitHub Repository**: 
   - Go to GitHub and create a new repository called `aerofinder-backend`.
   - Upload the contents of the `flight-ai-app/` folder to this repository.
   - **Crucial**: Ensure `flights.db`, `ml/flight_price_model.pkl`, and `requirements.txt` are included.

2. **Connect to Railway**:
   - Create an account at [railway.app](https://railway.app).
   - Click **"New Project"** -> **"Deploy from GitHub repo"**.
   - Select your `aerofinder-backend` repo.
   - Railway will automatically see the `Procfile` and `requirements.txt` and start the server.
   - In the "Settings" tab of your service, click **"Generate Domain"**. You will get a URL like `https://aerofinder-production.up.railway.app`.

---

## Part 2: Deploy the Frontend (HTML)

1. **Update the API Link**:
   - Open your local `index.html`.
   - Find the lines that look like: ``let apiUrl = `http://localhost:8000/api/flights...` ``
   - Replace `http://localhost:8000` with your new Railway URL (e.g., `https://aerofinder-production.up.railway.app`).
   - Do this for the **Price Calendar** fetch call as well!

2. **Host on Netlify**:
   - Go to [netlify.com](https://netlify.com).
   - Drag and drop your `flight-price-api` folder onto the page.
   - Netlify will give you a public URL like `https://stunning-aerofinder.netlify.app`.

---

## Part 3: Share it!
Anyone with the Netlify link can now search for flights, see your ML predictions, and view the price heatmaps from anywhere in the world!
