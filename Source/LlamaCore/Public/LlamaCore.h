// Copyright 2025-current Getnamo.

#pragma once

#include <CoreMinimal.h>
#include <Modules/ModuleManager.h>

class FLlamaCoreModule final : public IModuleInterface
{
public:
  virtual void StartupModule() override;
  virtual void ShutdownModule() override;

  /** False when llama.cpp's libraries couldn't be loaded (Windows). Nothing may call llama.cpp, ggml or whisper.cpp then. */
  static LLAMACORE_API bool AreLibrariesLoaded();
};