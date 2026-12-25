import os,sys
from pathlib import Path
from playwright.sync_api import sync_playwright,expect

def test_workflow():
    url=os.getenv('BASE_URL','http://127.0.0.1:8080')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge' if sys.platform=='win32' else None,headless=True)
        page=browser.new_page(viewport={'width':1400,'height':1000})
        created=set()
        def track(response):
            if response.request.method=='POST' and response.ok:
                body=response.json()
                for row in body if isinstance(body,list) else [body]:
                    created.add(row['id'])
        page.on('response',track)
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(url)
        expect(page.locator('input[type=file]')).to_have_count(2)
        def click(name):page.get_by_role('button',name=name,exact=True).click()
        page.wait_for_load_state('networkidle')
        page.screenshot(path='docs/workspace.png',full_page=True)
        for i,name in enumerate(['reference_original','test_original']):
            page.locator('input[type=file]').nth(i).set_input_files(Path('test_samples')/(name+'.png'))
        expect(page.locator('.drop img')).to_have_count(2)
        click('Analyze Signature')
        expect(page.locator('#evidence figure')).to_have_count(9)
        page.wait_for_timeout(500)
        page.screenshot(path='docs/evidence.png',full_page=True)
        for label in ['Original','AI-generated','Fraud','Unknown','Blank','Replay']:
            click('Test '+label)
            expect(page.locator('.chosen')).to_have_text(label)
            expect(page.locator('.drop img')).to_have_count(2)
            click('Analyze Signature')
            expect(page.locator('#evidence')).to_be_visible()
            if label=='Replay':expect(page.locator('.warning')).to_contain_text('duplicate')
        click('Reset')
        expect(page.locator('.drop img')).to_have_count(0)
        click('Run all test cases')
        expect(page.locator('.row')).to_have_count(8)
        click('History')
        expect(page.locator('summary').first).to_be_visible()
        page.get_by_placeholder('Search records').fill('no-such-label')
        expect(page.locator('summary')).to_have_count(0)
        click('Performance')
        expect(page.get_by_text('CNN',exact=True)).to_be_visible()
        click('Toggle theme')
        expect(page.locator('html')).to_have_class('night')
        click('Verify')
        page.set_viewport_size({'width':390,'height':844})
        page.screenshot(path='docs/mobile.png',full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth')<=390
        click('Toggle theme')
        assert not errors
        for key in created:
            assert page.request.delete(url+'/api/history/'+key).ok
        browser.close()
