import axios from 'axios';

// Set VITE_API_URL to point the frontend at a different backend.
const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://127.0.0.1:5000',
});

export default api;
