import './style.css';
import { App } from './app';

const app = new App();

// Development hook for debugging in the browser console.
if (import.meta.env.DEV) {
  (window as unknown as { __modelmax: App }).__modelmax = app;
}
