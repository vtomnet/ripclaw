const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('api', {
  computer: (message) => ipcRenderer.invoke('tool:computer', message),
});
