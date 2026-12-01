// Where the Parchi backend (FastAPI on Render) lives.
// Leave empty when the backend serves this page itself (local dev / Render).
// For Vercel: set the PARCHI_API_URL environment variable in the Vercel project –
// build.sh writes it here at deploy time. Or hard-code it, e.g.
// window.PARCHI_API_URL = "https://parchi-api.onrender.com";
window.PARCHI_API_URL = window.PARCHI_API_URL || "";
