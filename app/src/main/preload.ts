import { contextBridge, ipcRenderer } from 'electron'
import type { JaenApi } from '../shared/api'

const api: JaenApi = {
  platform: process.platform,
  getState: () => ipcRenderer.invoke('state:get'),
  onState: (callback) => void ipcRenderer.on('state', (_e, state) => callback(state)),
  onLog: (callback) => void ipcRenderer.on('log', (_e, source, line) => callback(source, line)),
  getSettings: () => ipcRenderer.invoke('settings:get'),
  saveSettings: (settings, restart) => ipcRenderer.invoke('settings:save', settings, restart),
  getGlossary: () => ipcRenderer.invoke('glossary:get'),
  saveGlossary: (glossary) => ipcRenderer.invoke('glossary:save', glossary),
  askMicrophone: () => ipcRenderer.invoke('media:ask-microphone'),
  mediaStatus: () => ipcRenderer.invoke('media:status'),
  setOverlay: (open) => ipcRenderer.invoke('overlay:set', open),
  onOverlayClosed: (callback) => void ipcRenderer.on('overlay:closed', () => callback()),
  sendOverlay: (lines) => ipcRenderer.send('overlay:lines', lines),
  onOverlayLines: (callback) => void ipcRenderer.on('overlay:lines', (_e, lines) => callback(lines)),
  onOverlayStyle: (callback) => void ipcRenderer.on('overlay:style', (_e, style) => callback(style)),
  listModels: () => ipcRenderer.invoke('models:list'),
  downloadModel: (id) => ipcRenderer.invoke('models:download', id),
  cancelModel: (id) => ipcRenderer.invoke('models:cancel', id),
  importModel: (id) => ipcRenderer.invoke('models:import', id),
  chooseModelsDir: () => ipcRenderer.invoke('models:choose-dir'),
  onModelProgress: (callback) => void ipcRenderer.on('models:progress', (_e, progress) => callback(progress)),
  restartServices: () => ipcRenderer.invoke('services:restart'),
  e2eGet: () => ipcRenderer.invoke('e2e:get'),
  e2eStarted: () => ipcRenderer.invoke('e2e:started'),
  onE2eShow: (callback) => void ipcRenderer.on('e2e:show', (_e, name) => callback(name)),
  e2eDone: (result) => ipcRenderer.invoke('e2e:done', result),
  shotGet: () => ipcRenderer.invoke('shot:get'),
  shotReady: () => ipcRenderer.invoke('shot:ready'),
}

contextBridge.exposeInMainWorld('jaen', api)
