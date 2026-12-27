# NeuPlayerWebGPU: the player on WebGPU, through Dawn. It is all of apps/player
# but the display. docs/webgpu.md says what it leaves out.
neu_player_app(neu_player_webgpu
  BACKEND webgpu
  NAME NeuPlayerWebGPU
  IDENTIFIER dev.neu.player.webgpu
  ICON ../player/Icon.svg
  PACKAGE app_webgpu
  OUTPUT NEU_APP_WEBGPU
  SOURCES display.m painter.c
  LICENSES
    Dawn "${PROJECT_SOURCE_DIR}/cmake/licenses/dawn.txt"
    Abseil "${PROJECT_SOURCE_DIR}/cmake/licenses/abseil.txt"
)
neu_embed(neu_player_webgpu_core "${PROJECT_SOURCE_DIR}/shaders/webgpu/present.wgsl")
