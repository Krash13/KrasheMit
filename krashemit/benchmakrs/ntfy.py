import datetime
import random
from pathlib import Path

import matplotlib.pyplot as plt
import requests


class NtfySender:
    _y_dict = {
        'calls': 'Среднее число вызовов функции',
        'avg_iterations': 'Среднее количество итераций',
        'success_percent': 'Процент сходимости',
        'avg_time': 'Среднее время',
    }

    def __init__(
        self,
        topic: str,
        results: dict,
        x_param: str,
        method_name: str,
        plot_names: list,
        path: str = '',
        base_url: str = 'https://ntfy.sh',
        token: str | None = None,
        priority: str | int = 3,
        tags: list[str] | None = None,
        click: str | None = None,
    ):
        self.tag = f'#{method_name.replace(" ", "_")}_{datetime.datetime.now().strftime("%H_%M_%S_%d_%m_%Y")}'
        self.topic = topic
        self.results = results
        self.plot_names = plot_names
        self.x_param = x_param
        self.method_name = method_name
        self.body = ''
        self.path = path
        self.base_url = base_url.rstrip('/')
        self.url = f'{self.base_url}/{self.topic}'
        self.token = token
        self.priority = str(priority)
        self.tags = tags or []
        self.click = click
        self.timeout = 120

        for key, value in self.results[list(self.results.keys())[0]][0].input_args.items():
            if key != self.x_param:
                self.body += f'{key}: {value}\n'

    def _put_file(self, file_obj, filename: str, title: str | None = None):
        headers = self._base_headers(title=title, filename=filename)
        response = requests.put(
            self.url,
            data=file_obj,
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()

    def create_tables(self):
        paths = []
        for r_key in self.results:
            title = f"Тестовая функция: {r_key} / Метод: {self.method_name}"
            res = []
            x = [str(r.input_args.get(self.x_param)) for r in self.results[r_key]]
            res.append(x)
            head = [self.x_param]

            for key in self._y_dict:
                head.append(key)
                y = [str(getattr(r, key)) for r in self.results[r_key]]
                res.append(y)

            res = [list(row) for row in zip(*res)]
            fig, ax = plt.subplots(figsize=(12, max(2, len(res) * 0.5 + 1)))
            ax.axis('off')
            table_data = [head, *res]

            table = ax.table(
                cellText=table_data,
                cellLoc='center',
                loc='center'
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.4)

            fig.tight_layout()
            img_path = (
                f'{self.path}table_{datetime.datetime.now().strftime("%H_%M_%S_%d_%m_%Y")}_'
                f'{random.randint(0, 100000)}.png'
            )
            plt.savefig(img_path, bbox_inches='tight', dpi=200)
            plt.close(fig)
            paths.append((img_path, title))
        return paths

    def create_log_documents(self):
        result_text = ""
        for r_key in self.results:
            title = f"Тестовая функция: {r_key} / Метод: {self.method_name}"
            res = []
            x = [str(r.input_args.get(self.x_param)) for r in self.results[r_key]]
            res.append(x)
            head = [self.x_param]

            for key in self._y_dict:
                head.append(key)
                y = [str(getattr(r, key)) for r in self.results[r_key]]
                res.append(y)

            res = [list(row) for row in zip(*res)]
            table_data = [head, *res]

            result_text += f"{title}\n\n"
            for row in table_data:
                for i in row:
                    result_text += f"{i:<25} "
                result_text += '\n'
            result_text += '\n'

        file_path = (
            f'{self.path}log_{datetime.datetime.now().strftime("%H_%M_%S_%d_%m_%Y")}_'
            f'{random.randint(0, 100000)}.txt'
        )
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(result_text)
        return file_path

    def send(self):
        table_paths = self.create_tables()
        log_path = self.create_log_documents()

        for table_path, title in table_paths:
            caption = f"{self.tag}\n{title}\n{self.body}".strip()
            with open(table_path, 'rb') as img:
                self.send_image(img, caption, filename=Path(table_path).name)

        with open(log_path, 'rb') as f:
            self.send_file(f, f"#ПОЛНЫЙ_ЛОГ\n{self.body}".strip(), filename=Path(log_path).name)

        for plot_path in self.plot_names:
            with open(plot_path, 'rb') as img:
                self.send_image(img, f"{self.tag}\n{self.body}".strip(), filename=Path(plot_path).name)
    def _base_headers(self, title: str | None = None, filename: str | None = None) -> dict:
        headers = {
            'Priority': self.priority,
        }
        if title:
            # title только ASCII
            headers['Title'] = title
        if self.tags:
            # теги тоже без кириллицы
            headers['Tags'] = ','.join(self.tags)
        if self.click:
            headers['Click'] = self.click
        if filename:
            headers['Filename'] = filename
        if self.token:
            headers['Authorization'] = f'Bearer {self.token}'
        return headers

    def _post_text(self, message: str, title: str | None = None):
        headers = self._base_headers(title=title)
        # Markdown можно оставить, оно ASCII
        headers['Markdown'] = 'yes'
        response = requests.post(
            self.url,
            data=message.encode('utf-8'),
            headers=headers,
            timeout=self.timeout,
        )
        response.raise_for_status()

    def send_image(self, image, caption, filename: str | None = None):
        # title делаем латиницей
        if caption:
            self._post_text(caption, title="Image")
        self._put_file(image, filename=filename or 'image.png', title="Attachment")

    def send_file(self, file, caption, filename: str | None = None):
        if caption:
            self._post_text(caption, title="Log")
        self._put_file(file, filename=filename or 'document.txt', title="Attachment")