import { useState } from 'react';
import type { LoadedPhoto } from './components/imageLoader';
import { StartScreen } from './components/StartScreen';
import { UltrawideHint } from './components/UltrawideHint';
import { Workspace } from './components/Workspace';

export function App() {
  const [photo, setPhoto] = useState<LoadedPhoto | null>(null);

  if (!photo) {
    return <StartScreen onPhotoLoaded={setPhoto} />;
  }

  return (
    <>
      <Workspace
        photo={photo}
        onResetPhoto={() => setPhoto(null)}
        onReplacePhoto={setPhoto}
      />
      <UltrawideHint photo={photo} />
    </>
  );
}
