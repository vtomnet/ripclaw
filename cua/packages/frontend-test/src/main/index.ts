import { app, BrowserWindow, ipcMain } from 'electron';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { computerTool } from './tools.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

let mainWindow: BrowserWindow | null = null;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 800,
    height: 600,
    webPreferences: {
      preload: path.join(__dirname, 'preload/index.js'),
      contextIsolation: true
    }
  });

  mainWindow.loadFile('dist/renderer/index.html');

  mainWindow.webContents.openDevTools(); // DEV

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

function registerTools() {
  ipcMain.handle('tool:computer', async (_event, message: string) => {
    computerTool(message);
  });
}

app.whenReady().then(() => {
  createWindow();
  registerTools();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});
