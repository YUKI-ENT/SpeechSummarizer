(async () => {
  const menu = document.querySelector('.account-menu');
  document.addEventListener('click', event => {
    if (!menu.contains(event.target)) menu.open = false;
  });
  menu.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      menu.open = false;
      menu.querySelector('summary').focus();
    }
  });
  try {
    const response = await fetch('/account/me');
    if (!response.ok) throw Error();
    const account = await response.json();
    menu.querySelector('summary').textContent = account.username;
    menu.querySelector('.account-role').textContent = '現在の権限：' +
      (account.role === 'doctor' ? '医師（Doctor）' : '閲覧（Viewer）');
    menu.querySelector('[href="/account/totp"]').textContent =
      account.totp_enabled ? '二要素認証を無効化' : '二要素認証を有効化';
  } catch {
    menu.querySelector('.account-role').textContent = 'アカウント情報を取得できませんでした';
  }
})();
