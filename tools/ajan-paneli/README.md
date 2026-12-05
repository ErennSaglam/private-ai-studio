# Ajan Paneli

Ajan Paneli, Claude Code için yazılmış küçük bir eklentidir. Projenin `.claude/agents/` klasöründeki alt ajanları sohbetin yanında açılan bir panelde gösterir.

Panelde şunlar var:

- Ajanların hangi sırayla çalıştığını gösteren kısa bir akış şeması.
- Her ajan için bir kart. Kartta ajanın adı, Türkçe rolü, kullandığı model ve araçlar yazar. Ajanın şu anki durumu da görünür: boşta, çalışıyor, bitti, hata veya durduruldu.
- Ajanın son yaptığı iş, ne kadar önce yaptığı ve ne kadar sürdüğü.
- **Görev ver** ve **Hakkında konuş** düğmeleri. Bu düğmeler hiçbir şeyi kendi başına göndermez, yalnızca prompt kutusuna hazır bir metin yazar.
- **Son rapor** düğmesi. Ajanın son raporunu kartın içinde açar.
- **İzle** düğmesi. Ajan çalışırken onun ekranına geçer.
- **Durum raporu** ve **Cem Hoca özeti** düğmeleri.

Son çalışmalar ve raporlar oturumlar arasında saklanır.

## Kurulum

Eklenti bu reponun içinde duruyor. Proje klasöründe Claude Code'u açın ve prompt kutusuna şu iki satırı sırayla yazın. İlk satır bu repoyu bir eklenti kaynağı olarak ekler, ikinci satır paneli kurar.

```
/plugin marketplace add ./
/plugin install ajan-paneli@private-ai-studio
```

Projeyi GitHub'dan klonlamadan kurmak için şu satırı kullanın:

```
/plugin install ajan-paneli --marketplace ErennSaglam/private-ai-studio
```

Panel her oturumun başında kendiliğinden açılır. Kapatırsanız `/ajanlar` yazarak yeniden açabilirsiniz.

## Güncelleme

Panelin kodu `tools/ajan-paneli/hooks/register.tsx` dosyasında. Dosyayı değiştirdikten sonra Claude Code'da `/reload-plugins` yazmanız yeterli; yeniden kurulum gerekmez.

Claude Code güncellendikten sonra eklentinin hâlâ geçerli olduğunu şu komutla kontrol edebilirsiniz:

```bash
claude plugin validate tools/ajan-paneli
```

## Gereksinimler

- Claude Code (terminal veya VS Code eklentisi).
- Projede `.claude/agents/` klasörü. Panel ajan listesini bu klasörden okur.
