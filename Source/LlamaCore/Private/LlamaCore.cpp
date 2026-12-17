// Copyright 2025-current Getnamo.

#include "LlamaCore.h"
#include "LlamaUtility.h"

#if PLATFORM_WINDOWS
#include "HAL/FileManager.h"
#include "HAL/PlatformProcess.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#endif

namespace
{
	bool bLibrariesLoaded = true;

#if PLATFORM_WINDOWS
	// llama.cpp's DLLs are delay-loaded (LlamaCore.Build.cs), so they can be loaded from wherever they are:
	// - next to the module or the game's exe, where compiling a project puts them
	// - in the plugin's own folder. A plugin built on its own (Fab, "Package...") only has them there
	bool LoadLibraries()
	{
		TArray<FString> Folders;
#if !IS_MONOLITHIC
		Folders.Add(FPaths::GetPath(FModuleManager::Get().GetModuleFilename(TEXT("LlamaCore"))));
#endif
		Folders.Add(FPlatformProcess::BaseDir());
		if (const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("Llama")))
		{
			Folders.Add(Plugin->GetBaseDir() / TEXT("ThirdParty/LlamaCpp/Binaries/Win64"));
			Folders.Add(Plugin->GetBaseDir() / TEXT("Source/ThirdParty/LlamaCpp/Bin/Win64"));
		}

		// Each library after the ones it needs. They stay loaded until the process ends
		static const TCHAR* Libraries[] = {
			TEXT("ggml-base.dll"), TEXT("ggml-cpu.dll"), TEXT("ggml-vulkan.dll"), TEXT("ggml.dll"), TEXT("llama.dll"),
			TEXT("mtmd.dll"), TEXT("llama-common.dll"), TEXT("llama-unreal-common.dll") };
		for (const FString& Folder : Folders)
		{
			const FString FullFolder = FPaths::ConvertRelativePathToFull(Folder);
			if (!IFileManager::Get().FileExists(*(FullFolder / TEXT("llama.dll"))))
			{
				continue;
			}
			FPlatformProcess::PushDllDirectory(*FullFolder);
			bool bOk = true;
			for (const TCHAR* Library : Libraries)
			{
				const FString Path = FullFolder / Library;
				// Custom llama.cpp builds may not have every backend
				if (IFileManager::Get().FileExists(*Path) && !FPlatformProcess::GetDllHandle(*Path))
				{
					UE_LOG(LlamaLog, Error, TEXT("Couldn't load %s. Local models won't work."), *Path);
					bOk = false;
					break;
				}
			}
			FPlatformProcess::PopDllDirectory(*FullFolder);
			return bOk;
		}
		UE_LOG(LlamaLog, Error, TEXT("llama.cpp's DLLs weren't found in: %s. Local models won't work."), *FString::Join(Folders, TEXT(", ")));
		return false;
	}
#endif
}

#define LOCTEXT_NAMESPACE "FLlamaCoreModule"

void FLlamaCoreModule::StartupModule()
{
	IModuleInterface::StartupModule();
#if PLATFORM_WINDOWS
	bLibrariesLoaded = LoadLibraries();
#endif
}

bool FLlamaCoreModule::AreLibrariesLoaded()
{
	return bLibrariesLoaded;
}

void FLlamaCoreModule::ShutdownModule()
{
	IModuleInterface::ShutdownModule();
}

#undef LOCTEXT_NAMESPACE

IMPLEMENT_MODULE(FLlamaCoreModule, LlamaCore)