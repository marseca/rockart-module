const { getDefaultConfig } = require('expo/metro-config');
const path = require('path');

const config = getDefaultConfig(__dirname);
const moduleRoot = path.resolve(__dirname, '..');

// El módulo vive en la carpeta padre: vigilarla y resolver sus dependencias
// SOLO desde example/node_modules (evita duplicar react / react-native).
config.watchFolders = [moduleRoot];
config.resolver.nodeModulesPaths = [path.resolve(__dirname, 'node_modules')];
config.resolver.extraNodeModules = { rockenhancer: moduleRoot };

module.exports = config;
