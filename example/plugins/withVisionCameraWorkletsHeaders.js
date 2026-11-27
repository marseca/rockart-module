// Config plugin: añade `Headers/Private/React-Core` a las rutas de cabeceras del pod
// VisionCameraWorklets.
//
// Con React Native precompilado (por defecto en Expo), VisionCameraWorklets importa el
// módulo Clang de RNWorklets, cuyo `WorkletsMessageThread.h` incluye
// `<React/RCTMessageThread.h>`. Esa cabecera solo está en `Headers/Private/React-Core`, que
// RNWorklets sí tiene en su ruta de búsqueda pero VisionCameraWorklets no, y el build falla con
// "'React/RCTMessageThread.h' file not found".
const { withPodfile } = require('expo/config-plugins');

const MARKER = '# rockenhancer: VisionCameraWorklets header search path';
const SNIPPET = `
    ${MARKER}
    installer.pods_project.targets.each do |target|
      next unless target.name == 'VisionCameraWorklets'
      target.build_configurations.each do |config|
        paths = config.build_settings['HEADER_SEARCH_PATHS'] || ['$(inherited)']
        paths = [paths] if paths.is_a?(String)
        config.build_settings['HEADER_SEARCH_PATHS'] = paths + ['"$(PODS_ROOT)/Headers/Private/React-Core"']
      end
    end
`;

module.exports = function withVisionCameraWorkletsHeaders(config) {
  return withPodfile(config, (cfg) => {
    const podfile = cfg.modResults.contents;
    if (!podfile.includes(MARKER)) {
      cfg.modResults.contents = podfile.replace(
        /post_install do \|installer\|\n/,
        (m) => m + SNIPPET,
      );
    }
    return cfg;
  });
};
