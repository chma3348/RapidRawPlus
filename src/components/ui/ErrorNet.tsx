import { Component, ReactNode } from 'react';
import i18next from 'i18next';

/**
 * Catches an error that would otherwise leave the whole window blank. Edits
 * are saved as they are made, so opening the interface again loses nothing.
 */
export default class ErrorNet extends Component<{ children: ReactNode }, { message: string | null }> {
  state = { message: null };

  static getDerivedStateFromError(error: unknown) {
    return { message: error instanceof Error ? error.message : String(error) };
  }

  render() {
    if (this.state.message === null) return this.props.children;
    return (
      <div
        role="alert"
        className="h-screen flex flex-col items-center justify-center gap-4 p-8 bg-bg-primary text-text-primary text-center"
      >
        <h1 className="text-lg font-semibold">
          {i18next.t('errorNet.title', { defaultValue: 'Something in the window stopped working' })}
        </h1>
        <p className="max-w-md text-sm text-text-secondary">
          {i18next.t('errorNet.body', {
            defaultValue: 'Your edits are saved as you make them. Reopen the window to carry on.',
          })}
        </p>
        <button
          className="px-4 py-2 rounded-md bg-accent text-button-text text-sm font-medium"
          onClick={() => window.location.reload()}
        >
          {i18next.t('errorNet.reload', { defaultValue: 'Reopen' })}
        </button>
        <p className="max-w-md text-xs text-text-secondary break-words">{this.state.message}</p>
      </div>
    );
  }
}
