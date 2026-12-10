# Monopoly NLP

Lokalna aplikacja badawcza do analizy komunikacji negocjacyjnej agentów w uproszczonej grze planszowej. Zapisuje powtórki rozgrywek i udostępnia analizę wiadomości metodami NLP. Działa w trybie demonstracyjnym albo z lokalnym modelem Qwen uruchamianym przez llama.cpp.

## Wymagania

- Python 3.11 z działającym Tkinterem i dostępem do środowiska graficznego.
- Aplikacja i testy korzystają wyłącznie z biblioteki standardowej Pythona. Plik requirements.txt nie zawiera zewnętrznych pakietów. Tkinter należy zainstalować razem z Pythonem albo jako pakiet systemowy.
- Dla automatycznego uruchomienia modelu: **Windows x64, karta NVIDIA zgodna z CUDA 12.4**, odpowiedni sterownik, pamięć RAM i wolne miejsce na dysku. Potrzebny jest Internet do pierwszego pobrania. Pliki modelu 14B zajmują ok. 9 GB, a 32B ok. 16 GB; silnik, pamięć podręczna, system i kontekst wymagają dodatkowych zasobów. Możliwość zmieszczenia modelu w VRAM zależy od konfiguracji.

## Pobranie i uruchomienie na Windows

1. Zainstaluj [Pythona 3.11](https://www.python.org/downloads/) z komponentem Tcl/Tk. Jeśli instalator oferuje dodanie Pythona do PATH, zaznacz tę opcję.
2. Sklonuj repozytorium lub pobierz je z GitHuba jako ZIP i rozpakuj:

       git clone https://github.com/PiotrKosiara/Projekt_NLP.git

3. Otwórz folder projektu i uruchom start.bat dwukrotnym kliknięciem. Można też uruchomić polecenie **py -3.11 run.py** w tym folderze.
4. Aby poznać aplikację bez pobierania modelu, odznacz **„Użyj lokalnego modelu”** i uruchom symulację. Decyzje będzie podejmować demonstracyjna polityka regułowa.

### Lokalny model

1. Zaznacz **„Użyj lokalnego modelu”** i wybierz wariant Qwen w aplikacji.
2. Użyj przycisku pobierania modelu. Aplikacja pobiera wybrany model GGUF, serwer llama.cpp i biblioteki CUDA; pliki są przechowywane lokalnie.
3. Po pobraniu użyj opcji **„Sprawdź model lokalny”**, a następnie uruchom symulację. Pobieranie i pierwsze uruchomienie dużego modelu mogą potrwać długo.

Wariant 32B może wymagać podziału modelu między VRAM a RAM; wariant 14B jest mniejszy. Ustawienia aplikacji są przygotowane przede wszystkim dla RTX 3060 z 12 GB VRAM i nie gwarantują działania na każdej karcie. Do działania lokalnego modelu nie jest potrzebna Ollama ani zewnętrzny klucz API.

## Linux i macOS

Tryb demonstracyjny można uruchomić przez **python3 run.py** z katalogu projektu. Wymaga Pythona 3.11, Tkintera i środowiska graficznego; na systemach Debian/Ubuntu Tkinter jest zazwyczaj dostępny jako pakiet python3-tk. Odznacz w aplikacji **„Użyj lokalnego modelu”**. Automatyczny instalator i uruchamianie dołączonego serwera modelu są obecnie przeznaczone dla Windows x64 z NVIDIA CUDA.

## Korzystanie z aplikacji

- Wybierz liczbę agentów, limit rund, ziarno i tryb komunikacji, a następnie uruchom symulację.
- Tryby to **brak komunikacji**, **komunikaty strukturalne** oraz **język naturalny**. W trybie bez komunikacji agenci nie tworzą także ofert.
- Przebiegi trafiają do folderu runs/. Zakładka **Powtórki** odtwarza je bez ponownego uruchamiania modelu.
- Zakładka **Wyniki NLP** analizuje wybrany zapis w trybie języka naturalnego: dopasowuje bezpośrednie pary wiadomość--odpowiedź, porównuje podobieństwo TF-IDF z losowym przetasowaniem w obrębie agenta i pokazuje przykłady wraz ze statusem oferty. Raport JSON i eksport par CSV trafiają do reports/; obliczenia są lokalne i nie uruchamiają modelu.

Parametry, zapisy, raporty i pobrane pliki modeli są lokalne i nie są częścią repozytorium. Model dostaje aktualny stan, oczekujące oferty i do ośmiu ostatnich wiadomości otrzymanych przez agenta. Aplikacja zapisuje wyniki w folderze projektu, więc użytkownik musi mieć prawo do zapisu w tym folderze.

## Testy

Na Windows uruchom test.bat, a na dowolnym systemie z Pythonem:

    python -m unittest discover -s tests -t . -v

W testach klienta modelu wykorzystywana jest lokalna atrapa serwera HTTP; testy nie sprawdzają jakości rzeczywistego modelu ani nie pobierają jego wag.

## Struktura

- src/monopoly_nlp/game/ — mechanika gry;
- src/monopoly_nlp/agents/ — decyzje agentów i lokalny model;
- src/monopoly_nlp/nlp/ — odczyt wiadomości z powtórek, tokenizacja i analiza dopasowania leksykalnego;
- src/monopoly_nlp/persistence/ — zapis powtórek;
- src/monopoly_nlp/ui/ — interfejs;
- tests/ — testy aplikacji.
