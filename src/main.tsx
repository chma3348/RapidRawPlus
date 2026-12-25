import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App';
import ErrorNet from './components/ui/ErrorNet';
import { installFrontendLogBridge } from './utils/frontendLogBridge';
import './styles.css';

installFrontendLogBridge();

const root = createRoot(document.getElementById('root')!);
root.render(
  <React.StrictMode>
    <ErrorNet>
      <App />
    </ErrorNet>
  </React.StrictMode>,
);
